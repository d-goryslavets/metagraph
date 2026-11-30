#include "server_request.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "server_utils.hpp"


namespace mtg {
namespace cli {

SearchRequest parse_search_request(const Json::Value &json, const Config &server_config) {
    // "graphs" and "in_ram" are read by the server. Older Python clients send "count_labels"
    check_request_fields(json, { "FASTA", "align", "discovery_fraction", "min_exact_match",
                                 "max_num_nodes_per_seq_char", "top_labels", "query_coords",
                                 "query_counts", "with_signature", "abundance_sum", "query_reads",
                                 "flank_length", "max_query_distance", "fwd_and_reverse", "joint_query",
                                 "min_identity", "min_coverage",
                                 "graphs", "in_ram", "count_labels" });
    if (json["FASTA"].isNull())
        throw std::invalid_argument("Missing or null 'FASTA' field. Provide input sequences in FASTA format.");

    SearchRequest request{json["FASTA"].asString(), server_config,
                          json.get("align", false).asBool()};
    auto &config = request.config;
    config.discovery_fraction
            = json.get("discovery_fraction", config.discovery_fraction).asDouble();
    config.alignment_min_exact_match
            = json.get("min_exact_match", config.alignment_min_exact_match).asDouble();
    config.alignment_max_nodes_per_seq_char = json.get(
            "max_num_nodes_per_seq_char", config.alignment_max_nodes_per_seq_char).asDouble();

    if (config.discovery_fraction < 0.0 || config.discovery_fraction > 1.0) {
        throw std::invalid_argument(
                "'discovery_fraction' must be in [0, 1]. Received "
                + std::to_string(config.discovery_fraction));
    }
    if (config.alignment_min_exact_match < 0.0
            || config.alignment_min_exact_match > 1.0) {
        throw std::invalid_argument(
                "'min_exact_match' must be in [0, 1]. Received "
                + std::to_string(config.alignment_min_exact_match));
    }

    config.num_top_labels = json.get("top_labels", config.num_top_labels).asInt();
    if (json.get("query_reads", false).asBool()) {
        config.query_mode = READS;
    } else if (json.get("query_coords", false).asBool()) {
        config.query_mode = COORDS;
    } else if (json.get("query_counts", false).asBool()) {
        config.query_mode = COUNTS;
    } else if (json.get("with_signature", false).asBool()) {
        config.query_mode = SIGNATURE;
    } else if (json.get("abundance_sum", false).asBool()) {
        config.query_mode = COUNTS_SUM;
    } else {
        config.query_mode = MATCHES;
    }

    // read extraction only
    if (!json["flank_length"].isNull()) {
        if (!json["flank_length"].isUInt64())
            throw std::invalid_argument("'flank_length' must be a non-negative integer");
        config.flank_length = json["flank_length"].asUInt64();
    }
    if (!json["max_query_distance"].isNull()) {
        if (!json["max_query_distance"].isUInt64())
            throw std::invalid_argument("'max_query_distance' must be a non-negative integer");
        config.max_query_distance = json["max_query_distance"].asUInt64();
    }
    const std::pair<const char *, double *> fractions[] = {
        { "min_identity", &config.alignment_min_identity },
        { "min_coverage", &config.alignment_min_coverage },
    };
    for (const auto &[field, value] : fractions) {
        if (json[field].isNull())
            continue;
        if (!json[field].isNumeric() || json[field].asDouble() < 0 || json[field].asDouble() > 1)
            throw std::invalid_argument(std::string("'") + field + "' must be in [0, 1]");
        if (config.query_mode != READS || !request.align)
            throw std::invalid_argument(std::string("'") + field + "' requires 'query_reads' and 'align'");
        *value = json[field].asDouble();
    }
    config.forward_and_reverse
            = json.get("fwd_and_reverse", config.forward_and_reverse).asBool();
    config.joint_query = json.get("joint_query", config.joint_query).asBool();
    if (config.query_mode != READS
            && (!json["flank_length"].isNull() || !json["max_query_distance"].isNull()
                    || !json["fwd_and_reverse"].isNull() || !json["joint_query"].isNull()))
        throw std::invalid_argument("'flank_length', 'max_query_distance', 'fwd_and_reverse' "
                                    "and 'joint_query' require 'query_reads'");
    if (config.joint_query && config.forward_and_reverse)
        throw std::invalid_argument("'joint_query' can't be combined with 'fwd_and_reverse'");
    if (config.joint_query && request.align)
        throw std::invalid_argument("'joint_query' can't be combined with 'align'");
    return request;
}

} // namespace cli
} // namespace mtg
