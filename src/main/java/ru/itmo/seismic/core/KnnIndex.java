package ru.itmo.seismic.core;

import java.util.List;

public interface KnnIndex {
    String name();

    void build(List<SparseVector> documents);

    List<SearchResult> search(SparseVector query, int k);

    long estimatedBytes();
}
