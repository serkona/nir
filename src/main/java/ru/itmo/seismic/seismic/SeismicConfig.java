package ru.itmo.seismic.seismic;

public final class SeismicConfig {
    private final int nPostings;
    private final int blockSize;
    private final int summaryComponents;
    private final int queryCut;
    private final float heapFactor;
    private final boolean selectByAbsoluteValue;
    private final boolean sortFirstPostingList;

    private SeismicConfig(
            int nPostings,
            int blockSize,
            int summaryComponents,
            int queryCut,
            float heapFactor,
            boolean selectByAbsoluteValue,
            boolean sortFirstPostingList
    ) {
        if (nPostings <= 0) {
            throw new IllegalArgumentException("nPostings must be positive");
        }
        if (blockSize <= 0) {
            throw new IllegalArgumentException("blockSize must be positive");
        }
        if (queryCut <= 0) {
            throw new IllegalArgumentException("queryCut must be positive");
        }
        if (summaryComponents <= 0) {
            throw new IllegalArgumentException("summaryComponents must be positive");
        }
        this.nPostings = nPostings;
        this.blockSize = blockSize;
        this.summaryComponents = summaryComponents;
        this.queryCut = queryCut;
        this.heapFactor = heapFactor;
        this.selectByAbsoluteValue = selectByAbsoluteValue;
        this.sortFirstPostingList = sortFirstPostingList;
    }

    public static SeismicConfig defaultConfig() {
        return new SeismicConfig(20_000, 128, 256, 16, 0.70f, true, true);
    }

    public SeismicConfig withNPostings(int value) {
        return new SeismicConfig(value, blockSize, summaryComponents, queryCut, heapFactor, selectByAbsoluteValue, sortFirstPostingList);
    }

    public SeismicConfig withBlockSize(int value) {
        return new SeismicConfig(nPostings, value, summaryComponents, queryCut, heapFactor, selectByAbsoluteValue, sortFirstPostingList);
    }

    public SeismicConfig withSummaryComponents(int value) {
        return new SeismicConfig(nPostings, blockSize, value, queryCut, heapFactor, selectByAbsoluteValue, sortFirstPostingList);
    }

    public SeismicConfig withQueryCut(int value) {
        return new SeismicConfig(nPostings, blockSize, summaryComponents, value, heapFactor, selectByAbsoluteValue, sortFirstPostingList);
    }

    public SeismicConfig withHeapFactor(float value) {
        return new SeismicConfig(nPostings, blockSize, summaryComponents, queryCut, value, selectByAbsoluteValue, sortFirstPostingList);
    }

    public SeismicConfig withSelectByAbsoluteValue(boolean value) {
        return new SeismicConfig(nPostings, blockSize, summaryComponents, queryCut, heapFactor, value, sortFirstPostingList);
    }

    public SeismicConfig withSortFirstPostingList(boolean value) {
        return new SeismicConfig(nPostings, blockSize, summaryComponents, queryCut, heapFactor, selectByAbsoluteValue, value);
    }

    public int nPostings() {
        return nPostings;
    }

    public int blockSize() {
        return blockSize;
    }

    public int summaryComponents() {
        return summaryComponents;
    }

    public int queryCut() {
        return queryCut;
    }

    public float heapFactor() {
        return heapFactor;
    }

    public boolean selectByAbsoluteValue() {
        return selectByAbsoluteValue;
    }

    public boolean sortFirstPostingList() {
        return sortFirstPostingList;
    }

    @Override
    public String toString() {
        return "nPostings=" + nPostings
                + ",blockSize=" + blockSize
                + ",summaryComponents=" + summaryComponents
                + ",queryCut=" + queryCut
                + ",heapFactor=" + heapFactor
                + ",selectByAbsoluteValue=" + selectByAbsoluteValue
                + ",sortFirstPostingList=" + sortFirstPostingList;
    }
}
