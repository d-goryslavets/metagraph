#include "extract_reads.hpp"

#include <algorithm>
#include <cassert>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "cli/config/config.hpp"
#include "common/logger.hpp"
#include "graph/alignment/aligner_labeled.hpp"
#include "common/threads/threading.hpp"
#include "common/unix_tools.hpp"
#include "seq_io/sequence_io.hpp"


namespace mtg {
namespace cli {

using mtg::common::logger;
using mtg::graph::AnnotatedDBG;
using mtg::graph::DeBruijnGraph;
using mtg::graph::ExtractedRead;

namespace {

// Writes records to a file or the standard output. Thread-safe.
class RecordWriter {
  public:
    // writes to the standard output if |filename| is empty
    explicit RecordWriter(const std::string &filename)
          : name_(filename.size() ? filename : "standard output") {
        if (filename.size()) {
            file_.open(filename);
            if (!file_)
                throw std::runtime_error(fmt::format("Cannot open file '{}' for writing", filename));
        }
    }

    void write(const std::string &record) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::ostream &out = file_.is_open() ? file_ : std::cout;
        out << record << '\n';
        if (!out)
            throw std::runtime_error(fmt::format("Cannot write extracted reads to '{}'", name_));
    }

    // make the records written so far visible to the reader of the output
    void flush() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::ostream &out = file_.is_open() ? file_ : std::cout;
        out.flush();
        if (!out)
            throw std::runtime_error(fmt::format("Cannot write extracted reads to '{}'", name_));
    }

  private:
    std::mutex mutex_;
    std::string name_;
    std::ofstream file_;
};

// The fraction of matches among the aligned columns (matches, mismatches, insertions and
// deletions) of |alignment|
double get_identity(const graph::align::Alignment &alignment) {
    using graph::align::Cigar;
    size_t num_columns = 0;
    for (const auto &[op, length] : alignment.get_cigar().data()) {
        if (op != Cigar::CLIPPED && op != Cigar::NODE_INSERTION)
            num_columns += length;
    }
    return num_columns ? (double)alignment.get_cigar().get_num_matches() / num_columns : 0;
}

// Align |query| to each label of the graph and extract the reads containing each of the
// alignments that pass the identity and coverage thresholds
size_t extract_aligned(const Config &config,
                       const AnnotatedDBG &anno_graph,
                       const graph::align::DBGAlignerConfig &aligner_config,
                       const graph::ReadExtractor &extractor,
                       const ReadQuery &query,
                       const ReadCallback &callback) {
    using graph::align::Alignment;
    const DeBruijnGraph &graph = anno_graph.get_graph();
    const std::string &sequence = query.sequence.sequence;
    if (sequence.empty())
        return 0;

    // the best alignment of every label is kept, however far its score is from the best label
    graph::align::DBGAlignerConfig labeled_config = aligner_config;
    labeled_config.rel_score_cutoff = 0;
    const graph::align::LabeledAligner<> aligner(graph, labeled_config, anno_graph.get_annotator());
    const auto &revised_config = aligner.get_config();
    const auto max_score = revised_config.match_score(sequence)
            + revised_config.left_end_bonus + revised_config.right_end_bonus;

    const graph::align::AlignmentResults alignments = aligner.align(sequence);

    // The reads are extracted around contiguous paths of k-mers. A chained alignment jumps
    // between parts of the graph (npos nodes in its path), so each of its contiguous segments is
    // a path of its own. The alignments of different labels to the same path are merged.
    struct Path {
        const Alignment *best = nullptr;  // the best-scoring alignment containing the path
        size_t begin = 0;                 // the index of the first node of the path in |best|
        std::vector<graph::ReadExtractor::Column> columns;
        bool all_labels = false;          // an alignment without labels holds for any label
    };
    std::map<std::vector<DeBruijnGraph::node_index>, Path> paths;
    size_t num_passed = 0;
    size_t num_chained = 0;
    for (const Alignment &alignment : alignments) {
        if (alignment.empty())
            continue;
        const double coverage = (double)alignment.get_query_view().size() / sequence.size();
        if (coverage < config.alignment_min_coverage
                || get_identity(alignment) < config.alignment_min_identity)
            continue;
        ++num_passed;

        const auto &nodes = alignment.get_nodes();
        if (std::find(nodes.begin(), nodes.end(), DeBruijnGraph::npos) != nodes.end())
            ++num_chained;
        for (auto it = nodes.begin(); it != nodes.end(); ) {
            if (*it == DeBruijnGraph::npos) {
                ++it;
                continue;
            }
            auto end = std::find(it, nodes.end(), DeBruijnGraph::npos);
            Path &path = paths[std::vector<DeBruijnGraph::node_index>(it, end)];
            if (!path.best || path.best->get_score() < alignment.get_score()) {
                path.best = &alignment;
                path.begin = it - nodes.begin();
            }
            path.columns.insert(path.columns.end(),
                                alignment.label_columns.begin(), alignment.label_columns.end());
            path.all_labels |= alignment.label_columns.empty();
            it = end;
        }
    }
    logger->trace("Query '{}': {} alignments, {} pass the thresholds ({} chained), {} distinct paths",
                  query.sequence.name, alignments.size(), num_passed, num_chained, paths.size());

    const size_t k = graph.get_k();
    size_t num_reads = 0;
    for (auto &[nodes, path] : paths) {
        const Alignment &alignment = *path.best;
        // the sequence spelled by the path is reported as the query, as in the other query modes
        const size_t offset = alignment.get_offset();
        std::string spelled = graph.get_node_sequence(alignment.get_nodes().front()).substr(0, offset)
                                + std::string(alignment.get_sequence());
        if (alignment.get_nodes().front() == DeBruijnGraph::npos)
            spelled = std::string(offset, '$') + std::string(alignment.get_sequence());
        assert(path.begin + nodes.size() + k - 1 <= spelled.size());
        std::string aligned = spelled.substr(path.begin, nodes.size() + k - 1);
        assert(aligned.find('$') == std::string::npos);

        // the position in the query aligned to the first character of the path
        // (node i of the alignment starts at character i - offset of its sequence)
        uint64_t query_pos = alignment.get_clipping();
        if (path.begin > offset) {
            const size_t target = path.begin - offset;
            size_t seq_pos = 0;
            for (const auto &[op, length] : alignment.get_cigar().data()) {
                using graph::align::Cigar;
                if (seq_pos >= target)
                    break;
                switch (op) {
                    case Cigar::MATCH:
                    case Cigar::MISMATCH: {
                        size_t step = std::min<size_t>(length, target - seq_pos);
                        seq_pos += step;
                        query_pos += step;
                    } break;
                    case Cigar::INSERTION:
                        query_pos += length;
                        break;
                    case Cigar::DELETION:
                        seq_pos += std::min<size_t>(length, target - seq_pos);
                        break;
                    case Cigar::CLIPPED:
                    case Cigar::NODE_INSERTION:
                        break;
                }
            }
        }

        const std::vector<ReadQuery> aligned_query { {
            { query.sequence.id, query.sequence.name, std::move(aligned) },
            cli::Alignment { alignment.get_score(), max_score,
                             alignment.get_cigar().to_string(), alignment.get_orientation() }
        } };
        if (path.all_labels)
            path.columns.clear();
        extractor.call_reads_with_path(nodes, query_pos, std::move(path.columns),
            [&](ExtractedRead&& read) {
                callback(read, aligned_query);
                ++num_reads;
            }
        );
    }
    return num_reads;
}

} // namespace


std::string read_to_string(const ExtractedRead &read, const std::vector<ReadQuery> &queries) {
    assert(read.matches.size() == queries.size());

    std::vector<size_t> ids;
    std::vector<std::string> names;
    std::vector<uint64_t> query_pos;
    std::vector<uint64_t> read_pos;
    for (size_t i = 0; i < queries.size(); ++i) {
        ids.push_back(queries[i].sequence.id);
        names.push_back(get_sequence_name(queries[i].sequence, queries[i].alignment));
        query_pos.push_back(read.matches[i].query_pos);
        read_pos.push_back(read.matches[i].read_pos);
    }
    return fmt::format("{}\t{}\t{}\t{}\t{}\t{}", fmt::join(ids, ","), fmt::join(names, ","),
                       read.sequence, read.label,
                       fmt::join(query_pos, ","), fmt::join(read_pos, ","));
}

Json::Value read_to_json(const ExtractedRead &read, const std::vector<ReadQuery> &queries) {
    assert(read.matches.size() == queries.size());

    Json::Value root = get_label_as_json(read.label);
    root["read"] = read.sequence;
    root["queries"] = Json::Value(Json::arrayValue);
    for (size_t i = 0; i < queries.size(); ++i) {
        Json::Value &query = root["queries"].append(
                get_sequence_json(queries[i].sequence, queries[i].alignment));
        query["id"] = static_cast<Json::UInt64>(queries[i].sequence.id);
        query["query_pos"] = static_cast<Json::UInt64>(read.matches[i].query_pos);
        query["read_pos"] = static_cast<Json::UInt64>(read.matches[i].read_pos);
    }
    return root;
}

void call_extracted_reads(const Config &config,
                          const AnnotatedDBG &anno_graph,
                          const graph::align::DBGAlignerConfig *aligner_config,
                          const std::vector<std::string> &files,
                          const ReadCallback &callback,
                          const std::function<void()> &on_task_done) {
    const graph::ReadExtractionConfig extraction_config {
        .traversal_batch_size = config.traversal_batch_size,
        .column_batch_size = config.column_batch_size,
        .flank_length = config.flank_length,
        .max_query_distance = config.max_query_distance,
    };

    // |num_threads| threads decompress the annotations for these queries
    auto extract = [&](std::vector<ReadQuery> &queries, size_t num_threads) {
        graph::ReadExtractionConfig task_config = extraction_config;
        task_config.num_threads = num_threads;
        const graph::ReadExtractor extractor(anno_graph, task_config);

        size_t num_reads = 0;
        if (aligner_config) {
            // the queries are not joint (checked when parsing the options)
            assert(queries.size() == 1);
            num_reads = extract_aligned(config, anno_graph, *aligner_config, extractor,
                                        queries[0], callback);
        } else {
            std::vector<std::string_view> sequences;
            sequences.reserve(queries.size());
            for (const auto &query : queries) {
                sequences.push_back(query.sequence.sequence);
            }
            extractor.call_reads(sequences, [&](ExtractedRead&& read) {
                callback(read, queries);
                ++num_reads;
            });
        }
        if (on_task_done)
            on_task_done();
        logger->trace("Extracted {} reads for query '{}'{}", num_reads, queries[0].sequence.name,
                      queries.size() > 1 ? fmt::format(" and {} more", queries.size() - 1) : "");
    };

    // ids are unique across all files, as the reads are written to the same output
    size_t seq_count = 0;
    for (const auto &file : files) {
        logger->trace("Parsing sequences from file '{}'", file);
        Timer timer;
        size_t num_bp = 0;

        // a task that throws on a worker would terminate the process:
        // keep the first error and rethrow it
        // each task is a single query, or all queries of the file if they are queried jointly
        std::vector<std::vector<ReadQuery>> tasks;
        seq_io::FastaParser fasta_parser(file, config.forward_and_reverse);
        for (const seq_io::kseq_t &kseq : fasta_parser) {
            if (tasks.empty() || !config.joint_query)
                tasks.emplace_back();
            tasks.back().push_back({ { seq_count++, kseq.name.s, kseq.seq.s }, {} });
            num_bp += kseq.seq.l;
        }

        // the tasks run in parallel, a single task decompresses the annotations in parallel
        const size_t num_threads = get_num_threads();
        const size_t threads_per_task = tasks.size() == 1 ? num_threads : 1;

        std::exception_ptr error;
        std::mutex error_mutex;
        ThreadPool thread_pool(threads_per_task == 1 ? num_threads : 1, 1000);
        for (auto &queries : tasks) {
            thread_pool.enqueue([&](std::vector<ReadQuery> &queries) {
                try {
                    {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (error)
                            return;
                    }
                    extract(queries, threads_per_task);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error)
                        error = std::current_exception();
                }
            }, std::ref(queries));
        }
        thread_pool.join();
        if (error)
            std::rethrow_exception(error);

        logger->trace("File '{}' with {} base pairs was processed in {:.3f} sec, throughput: {:.1f} bp/s",
                      file, num_bp, timer.elapsed(), (double)num_bp / timer.elapsed());
    }
}

int extract_reads(const Config &config,
                  const AnnotatedDBG &anno_graph,
                  const graph::align::DBGAlignerConfig *aligner_config) {
    RecordWriter writer(config.outfbase);

    Json::StreamWriterBuilder json_builder;
    json_builder["indentation"] = ""; // one object per line

    call_extracted_reads(config, anno_graph, aligner_config, config.fnames,
        [&](const ExtractedRead &read, const std::vector<ReadQuery> &queries) {
            writer.write(config.output_json
                            ? Json::writeString(json_builder, read_to_json(read, queries))
                            : read_to_string(read, queries));
        },
        [&]() { writer.flush(); }
    );
    return 0;
}



} // namespace cli
} // namespace mtg
