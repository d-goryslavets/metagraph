#include "read_extraction.hpp"

#include <algorithm>
#include <cassert>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <tuple>

#include <fmt/format.h>

#include "annotation/coord_to_header.hpp"
#include "common/logger.hpp"
#include "common/unix_tools.hpp"
#include "graph/alignment/alignment.hpp"
#include "graph/representation/succinct/boss.hpp"
#include "graph/representation/succinct/dbg_succinct.hpp"


namespace mtg {
namespace graph {

using mtg::common::logger;
using mtg::annot::matrix::MultiIntMatrix;

using node_index = DeBruijnGraph::node_index;

namespace {

node_index to_node(annot::matrix::BinaryMatrix::Row row) {
    return AnnotatedDBG::anno_to_graph_index(row);
}

const MultiIntMatrix& get_coordinates(const AnnotatedDBG &anno_graph) {
    const auto *matrix = dynamic_cast<const MultiIntMatrix *>(
            &anno_graph.get_annotator().get_matrix());
    if (!matrix)
        throw std::invalid_argument("Annotation does not support k-mer coordinate queries");
    return *matrix;
}

// merge overlapping intervals
template <class Interval>
void merge_intervals(std::vector<Interval> *intervals) {
    std::sort(intervals->begin(), intervals->end(),
              [](const Interval &a, const Interval &b) { return a.start < b.start; });
    std::vector<Interval> merged;
    for (const Interval &interval : *intervals) {
        if (merged.size() && interval.start <= merged.back().end) {
            merged.back().end = std::max(merged.back().end, interval.end);
        } else {
            merged.push_back(interval);
        }
    }
    intervals->swap(merged);
}

// check if |coord| is in one of the sorted non-overlapping |ranges|
template <class Interval>
bool is_admissible(const std::vector<Interval> &ranges, uint64_t coord) {
    // the first interval that does not end before |coord|
    auto it = std::lower_bound(ranges.begin(), ranges.end(), coord,
        [](const Interval &interval, uint64_t coord) { return interval.end < coord; });
    return it != ranges.end() && coord >= it->start;
}

// check if the k-mers of the query have consecutive coordinates starting from |start|
template <class CoordMap, class Row>
bool query_matches_at(const CoordMap &coords, const std::vector<Row> &rows, uint64_t start) {
    auto it = coords.find(start);
    for (size_t i = 0; i < rows.size(); ++i, ++it) {
        if (it == coords.end() || it->first != start + i || it->second != rows[i])
            return false;
    }
    return true;
}

// the BOSS table of the graph if it is succinct, for faster navigation
const boss::BOSS* get_boss(const DeBruijnGraph &graph) {
    const auto *succinct = dynamic_cast<const DBGSuccinct *>(&graph);
    return succinct ? &succinct->get_boss() : nullptr;
}

} // namespace


ReadExtractor::ReadExtractor(const AnnotatedDBG &anno_graph, const ReadExtractionConfig &config)
      : anno_graph_(anno_graph),
        graph_(anno_graph.get_graph()),
        boss_(get_boss(graph_)),
        matrix_(get_coordinates(anno_graph)),
        config_(config) {
    // In the other modes, the k-mers of a read are indexed in their canonical form,
    // and hence they don't form a path in the graph.
    if (graph_.get_mode() != DeBruijnGraph::BASIC)
        throw std::invalid_argument("Reads can only be extracted from graphs in the basic mode");

    if (!config_.traversal_batch_size)
        throw std::invalid_argument("The traversal batch size must be positive");

    const auto *coord_to_header = anno_graph_.get_coord_to_header();
    if (coord_to_header && coord_to_header->num_columns() != matrix_.get_binary_matrix().num_columns()) {
        throw std::invalid_argument(fmt::format(
            "Incompatible number of columns in CoordToHeader and annotation matrix: {} != {}",
            coord_to_header->num_columns(), matrix_.get_binary_matrix().num_columns()));
    }
}

void ReadExtractor::call_reads(std::span<const std::string_view> sequences,
                               const std::function<void(ExtractedRead&&)> &callback) const {
    if (sequences.empty())
        return;

    std::vector<Query> queries;
    queries.reserve(sequences.size());
    std::vector<Column> columns;
    Timer timer;

    for (std::string_view sequence : sequences) {
        queries.push_back(map_query(sequence));
        if (queries.back().rows.empty())
            return;

        auto query_columns = get_columns_containing_query(queries.back().rows);
        if (queries.size() == 1) {
            columns = std::move(query_columns);
        } else {
            std::vector<Column> common;
            std::set_intersection(columns.begin(), columns.end(),
                                  query_columns.begin(), query_columns.end(),
                                  std::back_inserter(common));
            columns = std::move(common);
        }
        if (columns.empty())
            return;
    }

    logger->trace("Extracting reads from {} labels matching the query "
                  "(mapping and finding the labels: {:.3f} sec)", columns.size(), timer.elapsed());

    extract_in_batches(queries, columns, callback);
}

void ReadExtractor::call_reads_with_path(std::span<const node_index> nodes,
                                         uint64_t query_pos,
                                         std::vector<Column> columns,
                                         const std::function<void(ExtractedRead&&)> &callback) const {
    if (nodes.empty())
        return;

    Query query { .rows = {}, .pos = query_pos };
    query.rows.reserve(nodes.size());
    for (node_index node : nodes) {
        if (node == DeBruijnGraph::npos)
            throw std::invalid_argument("The path to extract the reads for has missing k-mers");
        query.rows.push_back(AnnotatedDBG::graph_to_anno_index(node));
    }

    if (columns.empty()) {
        columns = get_columns_containing_query(query.rows);
    } else {
        // the columns without the path are skipped when the admissible ranges are built
        std::sort(columns.begin(), columns.end());
        columns.erase(std::unique(columns.begin(), columns.end()), columns.end());
    }
    if (columns.empty())
        return;

    extract_in_batches({ query }, columns, callback);
}

void ReadExtractor::extract_in_batches(const std::vector<Query> &queries,
                                       std::span<const Column> columns,
                                       const std::function<void(ExtractedRead&&)> &callback) const {
    const size_t batch_size = config_.column_batch_size
                                ? std::min<uint64_t>(config_.column_batch_size, columns.size())
                                : columns.size();
    for (size_t i = 0; i < columns.size(); i += batch_size) {
        extract_from_columns(queries,
                             columns.subspan(i, std::min(batch_size, columns.size() - i)),
                             callback);
    }
}

ReadExtractor::Query ReadExtractor::map_query(std::string_view sequence) const {
    if (sequence.size() < graph_.get_k())
        return {};

    const std::vector<node_index> nodes = map_to_nodes(graph_, sequence);
    auto is_mapped = [](node_index node) { return node != DeBruijnGraph::npos; };
    auto begin = std::find_if(nodes.begin(), nodes.end(), is_mapped);
    if (begin == nodes.end())
        return {};

    auto end = std::find_if(nodes.rbegin(), nodes.rend(), is_mapped).base();

    // no read can contain a query with missing k-mers in the middle
    if (!std::all_of(begin, end, is_mapped))
        return {};

    Query query { .rows = {}, .pos = static_cast<uint64_t>(begin - nodes.begin()) };
    query.rows.reserve(end - begin);
    for (auto it = begin; it != end; ++it) {
        query.rows.push_back(AnnotatedDBG::graph_to_anno_index(*it));
    }
    return query;
}

std::vector<ReadExtractor::Column>
ReadExtractor::get_columns_containing_query(const std::vector<Row> &rows) const {
    const auto row_tuples = matrix_.get_row_tuples(rows, config_.num_threads);

    // the coordinates of the last k-mer for all matches of the query prefix
    std::unordered_map<Column, std::vector<uint64_t>> matches;
    for (const auto &[j, tuple] : row_tuples.front()) {
        matches.emplace(j, std::vector<uint64_t>(tuple.begin(), tuple.end()));
    }

    for (size_t i = 1; i < rows.size() && matches.size(); ++i) {
        std::unordered_map<Column, std::vector<uint64_t>> extended;
        for (const auto &[j, tuple] : row_tuples[i]) {
            auto it = matches.find(j);
            if (it == matches.end())
                continue;

            std::vector<uint64_t> coords;
            for (uint64_t coord : tuple) {
                if (coord && std::binary_search(it->second.begin(), it->second.end(), coord - 1))
                    coords.push_back(coord);
            }
            if (coords.size())
                extended.emplace(j, std::move(coords));
        }
        matches = std::move(extended);
    }

    std::vector<Column> columns;
    columns.reserve(matches.size());
    for (const auto &[j, coords] : matches) {
        columns.push_back(j);
    }
    std::sort(columns.begin(), columns.end());
    return columns;
}

void ReadExtractor::extract_from_columns(const std::vector<Query> &queries,
                                         std::span<const Column> columns,
                                         const std::function<void(ExtractedRead&&)> &callback) const {
    Timer timer;
    Paths paths = initialise_paths(queries, { columns.begin(), columns.end() });

    const AdmissibleRanges valid_ranges = build_admissible_ranges(paths, queries);
    if (valid_ranges.empty())
        return;

    NeighborCache neighbors;
    Boundaries starts;
    Boundaries ends;
    compute_initial_boundaries(paths, valid_ranges, &neighbors, &starts, &ends);
    const double init_time = timer.elapsed();

    std::unordered_set<Row> decoded;
    for (const Query &query : queries) {
        decoded.insert(query.rows.begin(), query.rows.end());
    }

    timer.reset();
    traverse(valid_ranges, std::move(decoded), &neighbors, &starts, &ends, &paths);
    const double traversal_time = timer.elapsed();

    timer.reset();
    size_t num_kmers = 0;
    for (Column j : columns) {
        // the k-mers of a column are not needed after its reads are called
        auto column_path = paths.extract(j);
        if (column_path && valid_ranges.count(j)) {
            num_kmers += column_path.mapped().size();
            call_column_reads(j, column_path.mapped(), queries, &neighbors, callback);
        }
    }
    logger->trace("Extracted reads from {} labels, {} k-mer occurrences -- initialisation: {:.3f} "
                  "sec, traversal: {:.3f} sec, reconstruction: {:.3f} sec",
                  valid_ranges.size(), num_kmers, init_time, traversal_time, timer.elapsed());
}

ReadExtractor::Paths
ReadExtractor::initialise_paths(const std::vector<Query> &queries,
                                const std::unordered_set<Column> &columns) const {
    std::vector<Row> rows;
    for (const Query &query : queries) {
        rows.insert(rows.end(), query.rows.begin(), query.rows.end());
    }

    const auto row_tuples = matrix_.get_row_tuples_in_columns(rows, columns, config_.num_threads);

    Paths paths;
    for (size_t i = 0; i < rows.size(); ++i) {
        for (const auto &[j, coords] : row_tuples[i]) {
            CoordMap &path = paths[j];
            for (uint64_t coord : coords) {
                path.emplace(coord, rows[i]);
            }
        }
    }
    return paths;
}

std::vector<ReadExtractor::Interval>
ReadExtractor::find_query_clusters(const CoordMap &coords,
                                   const std::vector<Query> &queries) const {
    struct Occurrence {
        Interval interval;
        size_t query_id;
    };

    std::vector<Occurrence> occurrences;
    for (size_t q = 0; q < queries.size(); ++q) {
        const std::vector<Row> &rows = queries[q].rows;
        for (const auto &[coord, row] : coords) {
            if (row == rows.front() && query_matches_at(coords, rows, coord))
                occurrences.push_back({ { coord, coord + rows.size() - 1 }, q });
        }
    }

    std::sort(occurrences.begin(), occurrences.end(), [](const auto &a, const auto &b) {
        return std::tie(a.interval.start, a.query_id) < std::tie(b.interval.start, b.query_id);
    });

    // slide a window over the occurrences and report it whenever it covers all queries
    std::vector<Interval> clusters;
    std::vector<size_t> count(queries.size(), 0);
    std::multiset<uint64_t> ends;
    size_t num_covered = 0;
    auto left = occurrences.begin();

    for (const auto &[interval, query_id] : occurrences) {
        if (!count[query_id]++)
            ++num_covered;
        ends.insert(interval.end);

        while (num_covered == queries.size()) {
            const Interval span { left->interval.start, *ends.rbegin() };
            if (span.end - span.start <= config_.max_query_distance)
                clusters.push_back(span);

            ends.erase(ends.find(left->interval.end));
            if (!--count[left->query_id])
                --num_covered;
            ++left;
        }
    }
    return clusters;
}

ReadExtractor::AdmissibleRanges
ReadExtractor::build_admissible_ranges(const Paths &paths,
                                       const std::vector<Query> &queries) const {
    const uint64_t flank = config_.flank_length;

    AdmissibleRanges valid_ranges;
    for (const auto &[j, coords] : paths) {
        std::vector<Interval> ranges = find_query_clusters(coords, queries);
        if (ranges.empty())
            continue;

        for (auto &[start, end] : ranges) {
            start -= std::min(start, flank);
            end += std::min(std::numeric_limits<uint64_t>::max() - end, flank);
        }
        merge_intervals(&ranges);
        valid_ranges.emplace(j, std::move(ranges));
    }
    return valid_ranges;
}

void ReadExtractor::compute_initial_boundaries(const Paths &paths,
                                               const AdmissibleRanges &valid_ranges,
                                               NeighborCache *neighbors,
                                               Boundaries *starts,
                                               Boundaries *ends) const {
    for (const auto &[j, coords] : paths) {
        if (!valid_ranges.count(j))
            continue;

        // a segment breaks wherever the coordinates are not consecutive or
        // there is no edge between the k-mers (they belong to different reads)
        auto prev = coords.begin();
        (*starts)[j].insert(prev->first);
        for (auto it = std::next(prev); it != coords.end(); prev = it++) {
            if (it->first != prev->first + 1 || !has_edge(prev->second, it->second, neighbors)) {
                (*ends)[j].insert(prev->first);
                (*starts)[j].insert(it->first);
            }
        }
        (*ends)[j].insert(prev->first);
    }
}

void ReadExtractor::traverse(const AdmissibleRanges &valid_ranges,
                             std::unordered_set<Row> decoded,
                             NeighborCache *neighbors,
                             Boundaries *starts,
                             Boundaries *ends,
                             Paths *paths) const {
    std::unordered_set<Column> active_columns;
    for (const auto &[j, _] : valid_ranges) {
        active_columns.insert(j);
    }

    // Both directions are traversed at once, so that a k-mer reached from either side is
    // decoded only once. A column stays active while one of its read ends has a neighbor
    // whose annotation is not decoded yet, so a k-mer decoded for the active columns never
    // has to be decoded again.
    std::vector<Step> batch;
    std::unordered_set<Row> in_batch;
    double frontier_time = 0, expand_time = 0, decode_time = 0, update_time = 0;
    size_t num_batches = 0, num_rows = 0;
    Timer timer;
    while (true) {
        timer.reset();
        batch.clear();
        in_batch.clear();
        auto add_to_batch = [&](Row row, bool forward) {
            if (batch.size() < config_.traversal_batch_size && !decoded.count(row)
                    && in_batch.insert(row).second)
                batch.push_back({ row, forward });
        };
        std::unordered_set<Column> unfinished;
        collect_frontier(*paths, *ends, decoded, active_columns, true, neighbors,
                         add_to_batch, &unfinished);
        collect_frontier(*paths, *starts, decoded, active_columns, false, neighbors,
                         add_to_batch, &unfinished);
        // if all neighbors of the read ends are decoded and don't continue the reads,
        // the annotations of this column don't have to be decompressed anymore
        active_columns = std::move(unfinished);
        frontier_time += timer.elapsed();
        if (batch.empty())
            break;

        timer.reset();
        // Fill the rest of the batch with the k-mers further along the graph (breadth-first).
        // Otherwise, when only a few reads are extended, each batch would hold just the
        // next k-mer of each read, and the row-diff paths of adjacent k-mers, which mostly
        // coincide, would be decoded anew for each of them.
        for (size_t i = 0; i < batch.size() && batch.size() < config_.traversal_batch_size; ++i) {
            const auto [row, forward] = batch[i];
            for (Row next : get_neighbors(row, forward, neighbors)) {
                add_to_batch(next, forward);
            }
        }

        std::vector<Row> rows;
        rows.reserve(batch.size());
        for (const Step &step : batch) {
            rows.push_back(step.row);
        }
        expand_time += timer.elapsed();

        timer.reset();
        const auto row_tuples = matrix_.get_row_tuples_in_columns(rows, active_columns,
                                                                  config_.num_threads);
        decode_time += timer.elapsed();
        ++num_batches;
        num_rows += rows.size();

        timer.reset();
        decoded.insert(rows.begin(), rows.end());

        for (size_t i = 0; i < rows.size(); ++i) {
            for (const auto &[j, coords] : row_tuples[i]) {
                const auto &ranges = valid_ranges.at(j);
                CoordMap &path = paths->at(j);
                for (uint64_t coord : coords) {
                    if (is_admissible(ranges, coord))
                        path.emplace(coord, rows[i]);
                }
            }
        }

        refine_boundaries(*paths, active_columns, true, neighbors, ends);
        refine_boundaries(*paths, active_columns, false, neighbors, starts);
        update_time += timer.elapsed();
    }
    logger->trace("Traversal: {} batches, {} rows -- frontier: {:.3f} sec, expansion: {:.3f} sec, "
                  "decoding: {:.3f} sec, path update: {:.3f} sec",
                  num_batches, num_rows, frontier_time, expand_time, decode_time, update_time);
}

const std::vector<ReadExtractor::Row>&
ReadExtractor::get_neighbors(Row row, bool forward, NeighborCache *neighbors) const {
    auto &cache = forward ? neighbors->successors : neighbors->predecessors;
    auto [it, inserted] = cache.try_emplace(row);
    if (inserted) {
        // the first characters of the predecessors, needed for skipping the dummy k-mers,
        // are expensive to spell in BOSS (the rows of the dummy k-mers are not empty in
        // row-diff annotations, so they must be skipped)
        const auto kmers = forward ? graph_.outgoing_kmers(to_node(row))
                                   : graph_.incoming_kmers(to_node(row));
        for (auto [next, c] : kmers) {
            if (c != boss::BOSS::kSentinel)
                it->second.push_back(AnnotatedDBG::graph_to_anno_index(next));
        }
    }
    return it->second;
}

void ReadExtractor::refine_boundaries(const Paths &paths,
                                      const std::unordered_set<Column> &active_columns,
                                      bool forward,
                                      NeighborCache *neighbors,
                                      Boundaries *boundaries) const {
    for (auto &[j, coords] : *boundaries) {
        if (!active_columns.count(j))
            continue;

        // move each boundary along the path as far as possible
        const CoordMap &path = paths.at(j);
        std::set<uint64_t> refined;
        for (uint64_t coord : coords) {
            auto it = path.find(coord);
            assert(it != path.end());
            if (forward) {
                for (auto next = std::next(it); next != path.end()
                                                && next->first == it->first + 1
                                                && has_edge(it->second, next->second, neighbors); ++next) {
                    it = next;
                }
            } else {
                while (it != path.begin()) {
                    auto prev = std::prev(it);
                    if (prev->first + 1 != it->first || !has_edge(prev->second, it->second, neighbors))
                        break;
                    it = prev;
                }
            }
            refined.insert(it->first);
        }
        coords.swap(refined);
    }
}

template <class Callback>
void ReadExtractor::collect_frontier(const Paths &paths,
                                     const Boundaries &boundaries,
                                     const std::unordered_set<Row> &decoded,
                                     const std::unordered_set<Column> &active_columns,
                                     bool forward,
                                     NeighborCache *neighbors,
                                     const Callback &callback,
                                     std::unordered_set<Column> *unfinished) const {
    for (const auto &[j, coords] : boundaries) {
        if (!active_columns.count(j))
            continue;

        const CoordMap &path = paths.at(j);
        for (uint64_t coord : coords) {
            for (Row next : get_neighbors(path.at(coord), forward, neighbors)) {
                if (!decoded.count(next)) {
                    // the read possibly continues in this k-mer
                    callback(next, forward);
                    unfinished->insert(j);
                }
            }
        }
    }
}

void ReadExtractor::call_column_reads(Column column,
                                      const CoordMap &coords,
                                      const std::vector<Query> &queries,
                                      NeighborCache *neighbors,
                                      const std::function<void(ExtractedRead&&)> &callback) const {
    const auto *coord_to_header = anno_graph_.get_coord_to_header();
    const std::string &column_label = anno_graph_.get_annotator().get_label_encoder().decode(column);

    std::set<std::pair<uint64_t, uint64_t>> called;

    for (const Interval &cluster : find_query_clusters(coords, queries)) {
        // coordinates of the read (if known)
        std::pair<uint64_t, uint64_t> read { 0, std::numeric_limits<uint64_t>::max() };
        const std::string *label = &column_label;
        if (coord_to_header) {
            const size_t seq_id = coord_to_header->map_single_coord(column, cluster.start).first;
            read = coord_to_header->sequence_coords(column, seq_id);
            label = &coord_to_header->get_headers(column)[seq_id];
        }

        // The last k-mer of a read and the first k-mer of the next read in the same column
        // have consecutive coordinates as well. If the coordinates of the read are not known,
        // the reads are told apart by there being no edge between these k-mers.
        auto in_same_read = [&](auto it, auto next) {
            return next->first == it->first + 1 && has_edge(it->second, next->second, neighbors);
        };

        // all queries must match in the same read
        auto begin = coords.find(cluster.start);
        auto end = std::next(begin);
        bool same_read = cluster.end <= read.second;
        while (same_read && std::prev(end)->first < cluster.end) {
            same_read = end != coords.end() && in_same_read(std::prev(end), end);
            if (same_read)
                ++end;
        }
        if (!same_read)
            continue;

        // add the flanks, up to the ends of the read
        while (begin != coords.begin() && begin->first > read.first
                && cluster.start - begin->first < config_.flank_length
                && in_same_read(std::prev(begin), begin)) {
            --begin;
        }
        while (end != coords.end() && end->first <= read.second
                && end->first - cluster.end <= config_.flank_length
                && in_same_read(std::prev(end), end)) {
            ++end;
        }

        const uint64_t window_start = begin->first;
        const uint64_t window_end = std::prev(end)->first;
        if (!called.emplace(window_start, window_end).second)
            continue;

        std::vector<node_index> nodes;
        nodes.reserve(window_end - window_start + 1);
        for (auto it = begin; it != end; ++it) {
            nodes.push_back(to_node(it->second));
        }

        std::vector<ExtractedRead::Match> matches;
        matches.reserve(queries.size());
        for (const Query &query : queries) {
            // each query has a match in the window, as it covers the cluster
            auto it = begin;
            while (it->second != query.rows.front()
                    || window_end - it->first + 1 < query.rows.size()
                    || !query_matches_at(coords, query.rows, it->first)) {
                ++it;
                assert(it != end);
            }
            matches.push_back({ query.pos, it->first - window_start });
        }

        callback(ExtractedRead { spell(nodes), *label, std::move(matches) });
    }
}

bool ReadExtractor::has_edge(Row from, Row to, NeighborCache *neighbors) const {
    const auto &next = get_neighbors(from, true, neighbors);
    return std::find(next.begin(), next.end(), to) != next.end();
}

std::string ReadExtractor::spell(const std::vector<node_index> &path) const {
    if (!boss_)
        return align::spell_path(graph_, path);

    // the path is contiguous, so each next k-mer adds its last character
    std::string sequence = graph_.get_node_sequence(path.front());
    sequence.reserve(path.size() + graph_.get_k() - 1);
    for (size_t i = 1; i < path.size(); ++i) {
        sequence += boss_->decode(boss_->get_W(path[i]) % boss_->alph_size);
    }
    return sequence;
}

} // namespace graph
} // namespace mtg
