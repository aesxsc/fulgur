#pragma once

#include <algorithm>
#include <vector>

namespace fg::extreme {
// SA-IS with an implicit unique minimum after the last symbol. The returned
// suffix array includes that empty suffix at row zero. Each recursive input
// has at most half as many symbols as its parent.
template<class Symbol>
std::vector<unsigned> suffixes(const Symbol *input, unsigned size, unsigned alphabet) {
    const auto symbol = [&](unsigned i) { return i == size ? 0u : unsigned(input[i]) + 1; };
    std::vector<unsigned char> small(size + 1);
    small[size] = 1;
    for (unsigned i = size; i-- > 0;) {
        const unsigned a = symbol(i), b = symbol(i + 1);
        small[i] = a < b || (a == b && small[i + 1]);
    }
    const auto boundary = [&](unsigned i) { return i && small[i] && !small[i - 1]; };
    std::vector<unsigned> starts(alphabet + 2), cursor;
    std::vector<unsigned> positions;
    for (unsigned i = 0; i <= size; ++i) {
        ++starts[symbol(i) + 1];
        if (boundary(i)) positions.push_back(i);
    }
    for (unsigned i = 1; i < starts.size(); ++i) starts[i] += starts[i - 1];

    constexpr unsigned empty = ~0u;
    std::vector<unsigned> rows(size + 1);
    const auto induce = [&](const std::vector<unsigned> &seeds) {
        std::fill(rows.begin(), rows.end(), empty);
        cursor = starts;
        for (auto it = seeds.rbegin(); it != seeds.rend(); ++it)
            rows[--cursor[symbol(*it) + 1]] = *it;
        cursor = starts;
        for (unsigned pos : rows)
            if (pos != empty && pos && !small[pos - 1])
                rows[cursor[symbol(pos - 1)]++] = pos - 1;
        cursor = starts;
        for (unsigned i = size + 1; i-- > 0;) {
            const unsigned pos = rows[i];
            if (pos != empty && pos && small[pos - 1])
                rows[--cursor[symbol(pos - 1) + 1]] = pos - 1;
        }
    };
    induce(positions);
    if (positions.size() <= 1) return rows;

    // Name substrings through the next boundary, including its symbol.
    // Boundaries are nonadjacent, so halving their offsets is injective.
    // Compact the sorted non-sentinel boundaries into the front. At
    // most floor(size/2) survive, leaving the other half for names.
    unsigned count = 0;
    for (unsigned pos : rows)
        if (pos != size && boundary(pos)) rows[count++] = pos;
    unsigned *names = rows.data() + count;
    unsigned previous = size, distinct = 0;
    for (unsigned k = 0; k < count; ++k) {
        const unsigned pos = rows[k];
        for (unsigned j = 0;; ++j) {
            if (symbol(pos + j) != symbol(previous + j) || small[pos + j] != small[previous + j]) {
                ++distinct;
                break;
            }
            if (j && boundary(pos + j)) break;
        }
        names[pos / 2] = distinct - 1;
        previous = pos;
    }
    if (distinct == count) {
        positions[0] = size;
        std::copy_n(rows.begin(), count, positions.begin() + 1);
    } else {
        std::vector<unsigned> reduced(count);
        for (unsigned i = 0; i < count; ++i) reduced[i] = names[positions[i] / 2];
        // Do not retain a full suffix array at each recursion level.
        std::vector<unsigned>().swap(rows);
        auto sorted = suffixes(reduced.data(), count, distinct);
        for (auto &i : sorted) i = positions[i];
        positions.swap(sorted);
    }
    rows.resize(size + 1);
    induce(positions);
    return rows;
}
}
