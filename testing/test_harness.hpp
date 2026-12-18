#ifndef PI_TEST_HARNESS_HPP
#define PI_TEST_HARNESS_HPP

#include <cstdio>
#include <cstring>
#include <exception>
#include <sstream>
#include <string>
#include <vector>

namespace pi_test {

struct TestCase {
    const char* name;
    void (*fn)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

inline int& failureCount() {
    static int failures = 0;
    return failures;
}

inline int& checkCount() {
    static int checks = 0;
    return checks;
}

inline void fail(const char* file, int line, const std::string& message) {
    failureCount()++;
    std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, message.c_str());
}

inline int runAll(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : NULL;
    int ran = 0;
    for (size_t i = 0; i < registry().size(); ++i) {
        const TestCase& test = registry()[i];
        if (filter && std::strstr(test.name, filter) == NULL) continue;
        ++ran;
        const int before = failureCount();
        std::printf("[ RUN  ] %s\n", test.name);
        try {
            test.fn();
        } catch (const std::exception& e) {
            fail(__FILE__, __LINE__, std::string("uncaught exception: ") + e.what());
        } catch (...) {
            fail(__FILE__, __LINE__, "uncaught unknown exception");
        }
        std::printf("[ %s ] %s\n", failureCount() == before ? " OK " : "FAIL", test.name);
    }
    std::printf("%d test(s), %d check(s), %d failure(s)\n", ran, checkCount(), failureCount());
    return failureCount() == 0 ? 0 : 1;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) {
        TestCase test;
        test.name = name;
        test.fn = fn;
        registry().push_back(test);
    }
};

}  // namespace pi_test

#define TEST(name)                                                       \
    static void test_##name();                                           \
    static ::pi_test::Registrar registrar_##name(#name, test_##name);    \
    static void test_##name()

#define CHECK(cond)                                                      \
    do {                                                                 \
        ::pi_test::checkCount()++;                                       \
        if (!(cond)) ::pi_test::fail(__FILE__, __LINE__, #cond);         \
    } while (0)

#define CHECK_EQ(actual, expected)                                       \
    do {                                                                 \
        ::pi_test::checkCount()++;                                       \
        if (!((actual) == (expected))) {                                 \
            std::ostringstream oss;                                      \
            oss << #actual << " == " << #expected;                       \
            ::pi_test::fail(__FILE__, __LINE__, oss.str());              \
        }                                                                \
    } while (0)

#define CHECK_THROWS(expr)                                               \
    do {                                                                 \
        ::pi_test::checkCount()++;                                       \
        bool threw = false;                                              \
        try {                                                            \
            expr;                                                        \
        } catch (...) {                                                  \
            threw = true;                                                \
        }                                                                \
        if (!threw) ::pi_test::fail(__FILE__, __LINE__, "expected throw: " #expr); \
    } while (0)

#endif
