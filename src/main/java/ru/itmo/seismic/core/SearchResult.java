package ru.itmo.seismic.core;

public final class SearchResult {
    private final long id;
    private final float score;

    public SearchResult(long id, float score) {
        this.id = id;
        this.score = score;
    }

    public long id() {
        return id;
    }

    public float score() {
        return score;
    }
}
