package ru.itmo.seismic.bruteforce;

import ru.itmo.seismic.core.KnnIndex;
import ru.itmo.seismic.core.SearchResult;
import ru.itmo.seismic.core.SparseVector;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

public final class BruteForceKnn implements KnnIndex {
    private List<SparseVector> documents = List.of();
    private long estimatedBytes;

    @Override
    public String name() {
        return "bruteforce";
    }

    @Override
    public void build(List<SparseVector> documents) {
        this.documents = List.copyOf(documents);
        long bytes = 0;
        for (SparseVector document : documents) {
            bytes += document.estimatedBytes();
        }
        this.estimatedBytes = bytes;
    }

    @Override
    public List<SearchResult> search(SparseVector query, int k) {
        PriorityQueue<SearchResult> heap = new PriorityQueue<>(
                Comparator.comparingDouble(SearchResult::score)
                        .thenComparingLong(SearchResult::id));

        for (SparseVector document : documents) {
            float score = query.dot(document);
            SearchResult candidate = new SearchResult(document.id(), score);
            if (heap.size() < k) {
                heap.add(candidate);
            } else {
                SearchResult worst = heap.peek();
                if (candidate.score() > worst.score()
                        || (candidate.score() == worst.score() && candidate.id() < worst.id())) {
                    heap.poll();
                    heap.add(candidate);
                }
            }
        }

        ArrayList<SearchResult> results = new ArrayList<>(heap);
        results.sort(Comparator.comparingDouble(SearchResult::score).reversed()
                .thenComparingLong(SearchResult::id));
        return results;
    }

    @Override
    public long estimatedBytes() {
        return estimatedBytes;
    }
}
