// Model-independent checks for the pieces IndicConformer support added:
//   * center_pad_signal: torch "constant" and "reflect" STFT center padding,
//     including a signal shorter than the pad (periodic mirroring).
//   * MultiLangCfg::resolve_index_or_throw: language lookup, the default
//     language, and the errors for an empty or unknown language.
#include "mel.hpp"
#include "model_loader.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static bool pad_is(const std::vector<double>& x, int pad, bool reflect, const std::vector<double>& want) {
    std::vector<double> got;
    pk::center_pad_signal(x, pad, reflect, got);
    if (got != want) {
        std::fprintf(stderr, "  pad=%d reflect=%d got:", pad, (int)reflect);
        for (double v : got) std::fprintf(stderr, " %g", v);
        std::fprintf(stderr, "\n");
        return false;
    }
    return true;
}

static bool throws(const pk::MultiLangCfg& m, const std::string& lang, const char* must_contain) {
    try {
        m.resolve_index_or_throw(lang);
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(must_contain) != std::string::npos;
    }
    return false;
}

int main() {
    const std::vector<double> x = {1, 2, 3, 4, 5};
    // torch.nn.functional.pad(x, (3, 3), mode="constant" / "reflect")
    CHECK(pad_is(x, 3, false, {0, 0, 0, 1, 2, 3, 4, 5, 0, 0, 0}));
    CHECK(pad_is(x, 3, true, {4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2}));
    CHECK(pad_is(x, 4, true, {5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2, 1}));
    CHECK(pad_is(x, 0, true, x));
    // Shorter than the pad (torch refuses): mirroring continues with period 2*(S-1).
    CHECK(pad_is({1, 2}, 3, true, {2, 1, 2, 1, 2, 1, 2, 1}));
    // S < 2 cannot be mirrored: zeros.
    CHECK(pad_is({7}, 2, true, {0, 0, 7, 0, 0}));
    CHECK(pad_is({}, 2, true, {0, 0, 0, 0}));

    pk::MultiLangCfg m;
    m.present = true;
    m.languages = {"as", "hi", "ta"};
    CHECK(m.index_of("ta") == 2);
    CHECK(m.index_of("xx") == -1);
    CHECK(m.resolve_index_or_throw("hi") == 1);
    CHECK(throws(m, "", "needs a language"));       // no default: a language is required
    CHECK(throws(m, "xx", "unknown language 'xx'"));
    CHECK(throws(m, "xx", "as, hi, ta"));            // the message lists the valid codes
    m.default_lang = "ta";
    CHECK(m.resolve_index_or_throw("") == 2);
    CHECK(m.resolve_index_or_throw("as") == 0);

    if (g_fail) { std::fprintf(stderr, "test_indicconformer_unit: %d failure(s)\n", g_fail); return 1; }
    std::printf("test_indicconformer_unit: OK\n");
    return 0;
}
