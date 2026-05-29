package ru.itmo.seismic.lsh;

import ru.itmo.seismic.seismic.SeismicConfig;

public final class LshBlockConfig {
    private final int numTables;
    private final int hashBits;
    private final SeismicConfig seismic;

    private LshBlockConfig(int numTables, int hashBits, SeismicConfig seismic) {
        if (numTables <= 0) throw new IllegalArgumentException("numTables must be positive");
        if (hashBits <= 0 || hashBits > 30) throw new IllegalArgumentException("hashBits must be in [1,30]");
        this.numTables = numTables;
        this.hashBits = hashBits;
        this.seismic = seismic;
    }

    public static LshBlockConfig defaultConfig() {
        return new LshBlockConfig(20, 14, SeismicConfig.defaultConfig());
    }

    public LshBlockConfig withNumTables(int value) {
        return new LshBlockConfig(value, hashBits, seismic);
    }

    public LshBlockConfig withHashBits(int value) {
        return new LshBlockConfig(numTables, value, seismic);
    }

    public LshBlockConfig withSeismic(SeismicConfig value) {
        return new LshBlockConfig(numTables, hashBits, value);
    }

    public int numTables() { return numTables; }
    public int hashBits()  { return hashBits; }
    public SeismicConfig seismic() { return seismic; }

    @Override
    public String toString() {
        return "numTables=" + numTables + ",hashBits=" + hashBits + "," + seismic;
    }
}
