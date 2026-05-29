package ru.itmo.seismic.lshbuild;

import ru.itmo.seismic.seismic.SeismicConfig;

public final class LshBuildConfig {
    private final SeismicConfig seismic;
    private final int lshHashBits;

    private LshBuildConfig(SeismicConfig seismic, int lshHashBits) {
        if (lshHashBits < 1 || lshHashBits > 20) {
            throw new IllegalArgumentException("lshHashBits must be in [1, 20]");
        }
        this.seismic = seismic;
        this.lshHashBits = lshHashBits;
    }

    public static LshBuildConfig defaultConfig() {
        return new LshBuildConfig(SeismicConfig.defaultConfig(), 4);
    }

    public LshBuildConfig withSeismic(SeismicConfig seismic) {
        return new LshBuildConfig(seismic, lshHashBits);
    }

    public LshBuildConfig withLshHashBits(int bits) {
        return new LshBuildConfig(seismic, bits);
    }

    public SeismicConfig seismic() {
        return seismic;
    }

    public int lshHashBits() {
        return lshHashBits;
    }

    @Override
    public String toString() {
        return seismic.toString() + ",lshHashBits=" + lshHashBits;
    }
}
