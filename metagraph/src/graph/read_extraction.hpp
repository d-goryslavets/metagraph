#ifndef __READ_EXTRACTION_HPP__
#define __READ_EXTRACTION_HPP__

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "graph/annotated_dbg.hpp"
#include "annotation/int_matrix/base/int_matrix.hpp"


namespace mtg {
namespace graph {

namespace boss { class BOSS; }

struct ReadExtractionConfig {
    // number of nodes for which the annotations are decompressed at once
    uint64_t traversal_batch_size = 500;
    // number of columns (e.g., samples) to extract the reads from at once, 0 for all
    uint64_t column_batch_size = 0;
    // number of k-mers to add on each side of the span covering all queries
    uint64_t flank_length = 25'000;
    // maximum distance between the first and the last k-mer of the span covering all queries
    uint64_t max_query_distance = 25'000;
    // number of threads for decompressing the annotations of a batch
    size_t num_threads = 1;
};


// A read (contig, genome) containing all queries, or a window of it if it is longer than the flanks
struct ExtractedRead {
    struct Match {
        uint64_t query_pos; // position of the first k-mer of the query found in the graph
        uint64_t read_pos;  // position of that k-mer in |sequence|
    };

    std::string sequence;
    // the sequence header if a CoordToHeader mapping is loaded, the annotation label otherwise
    std::string label;
    // the first match of each query in |sequence|, in the order of the queries
    std::vector<Match> matches;
};


/**
 * Extracts the reads that contain the queries from a graph with indexed k-mer coordinates.
 *
 * The graph is traversed from the k-mers of the queries in both directions, and the read is
 * reconstructed from the k-mers whose coordinates are consecutive.
 */
class ReadExtractor {
  public:
    using Row = annot::matrix::BinaryMatrix::Row;
    using Column = annot::matrix::BinaryMatrix::Column;

    // Throws std::invalid_argument if |anno_graph| has no k-mer coordinates or its graph is
    // not in the basic mode. |anno_graph| must outlive this object.
    ReadExtractor(const AnnotatedDBG &anno_graph, const ReadExtractionConfig &config = {});

    /**
     * Calls |callback| for each read that contains all |queries|.
     * The reads are passed one by one and are not kept in memory.
     *
     * K-mers missing in the graph are only allowed at the ends of a query, and are ignored.
     * Thread-safe.
     */
    void call_reads(std::span<const std::string_view> queries,
                    const std::function<void(ExtractedRead&&)> &callback) const;

    /**
     * Calls |callback| for each read in |columns| that contains the path |nodes|, e.g. the
     * alignment of a query to the graph, which need not match the query exactly.
     * |query_pos| is reported as the position of the path in the query. If |columns| is
     * empty, all columns are searched.
     *
     * |nodes| must be a path in the graph without missing k-mers. Thread-safe.
     */
    void call_reads_with_path(std::span<const DeBruijnGraph::node_index> nodes,
                              uint64_t query_pos,
                              std::vector<Column> columns,
                              const std::function<void(ExtractedRead&&)> &callback) const;

  private:

    // rows (k-mers) of a single label, sorted by their coordinate
    using CoordMap = std::map<uint64_t, Row>;
    using Paths = std::unordered_map<Column, CoordMap>;
    using Boundaries = std::unordered_map<Column, std::set<uint64_t>>;

    // a query mapped to the graph
    struct Query {
        std::vector<Row> rows;
        uint64_t pos; // position of the first mapped k-mer
    };

    // coordinates from |start| to |end|, both included
    struct Interval {
        uint64_t start;
        uint64_t end;
    };
    using AdmissibleRanges = std::unordered_map<Column, std::vector<Interval>>;

    // the query is empty (no rows) if it can't be mapped to a path in the graph
    Query map_query(std::string_view sequence) const;

    // columns with k-mers that match the entire query and have consecutive coordinates
    std::vector<Column> get_columns_containing_query(const std::vector<Row> &rows) const;

    // extract the reads in batches of |config_.column_batch_size| columns
    void extract_in_batches(const std::vector<Query> &queries,
                            std::span<const Column> columns,
                            const std::function<void(ExtractedRead&&)> &callback) const;

    void extract_from_columns(const std::vector<Query> &queries,
                              std::span<const Column> columns,
                              const std::function<void(ExtractedRead&&)> &callback) const;

    Paths initialise_paths(const std::vector<Query> &queries,
                           const std::unordered_set<Column> &columns) const;

    // minimal spans covering at least one match of each query
    std::vector<Interval> find_query_clusters(const CoordMap &coords,
                                              const std::vector<Query> &queries) const;

    AdmissibleRanges build_admissible_ranges(const Paths &paths,
                                             const std::vector<Query> &queries) const;

    // The neighbors of k-mers, except for the dummy ones. Navigating the graph is expensive
    // and the same k-mers are visited repeatedly (by the columns sharing them, and by the
    // frontier, the batch filling and the edge checks), so each is computed once per extraction.
    struct NeighborCache {
        std::unordered_map<Row, std::vector<Row>> successors;
        std::unordered_map<Row, std::vector<Row>> predecessors;
    };

    void compute_initial_boundaries(const Paths &paths,
                                    const AdmissibleRanges &valid_ranges,
                                    NeighborCache *neighbors,
                                    Boundaries *starts,
                                    Boundaries *ends) const;

    // a k-mer to decode and the direction in which it was reached
    struct Step {
        Row row;
        bool forward;
    };

    // extend the reads from |starts| backwards and from |ends| forwards,
    // |decoded| is the set of rows whose annotations are already added to |paths|
    void traverse(const AdmissibleRanges &valid_ranges,
                  std::unordered_set<Row> decoded,
                  NeighborCache *neighbors,
                  Boundaries *starts,
                  Boundaries *ends,
                  Paths *paths) const;

    void refine_boundaries(const Paths &paths,
                           const std::unordered_set<Column> &active_columns,
                           bool forward,
                           NeighborCache *neighbors,
                           Boundaries *boundaries) const;

    // call the neighbors of the boundary k-mers in |active_columns| that are not decoded
    // yet, and add the columns with such neighbors to |unfinished|
    template <class Callback>
    void collect_frontier(const Paths &paths,
                          const Boundaries &boundaries,
                          const std::unordered_set<Row> &decoded,
                          const std::unordered_set<Column> &active_columns,
                          bool forward,
                          NeighborCache *neighbors,
                          const Callback &callback,
                          std::unordered_set<Column> *unfinished) const;

    // the successors (or predecessors) of the k-mer, except for the dummy ones
    const std::vector<Row>& get_neighbors(Row row, bool forward, NeighborCache *neighbors) const;

    void call_column_reads(Column column,
                           const CoordMap &coords,
                           const std::vector<Query> &queries,
                           NeighborCache *neighbors,
                           const std::function<void(ExtractedRead&&)> &callback) const;

    bool has_edge(Row from, Row to, NeighborCache *neighbors) const;

    // the sequence of a contiguous path of k-mers
    std::string spell(const std::vector<DeBruijnGraph::node_index> &path) const;

    const AnnotatedDBG &anno_graph_;
    const DeBruijnGraph &graph_;
    // set if the graph is DBGSuccinct
    const boss::BOSS *boss_;
    const annot::matrix::MultiIntMatrix &matrix_;
    const ReadExtractionConfig config_;
};

} // namespace graph
} // namespace mtg

#endif // __READ_EXTRACTION_HPP__
