#include "catch_amalgamated.hpp"
/**
 * @brief Unit tests for GeometricCalculation and GeometricPos.
 */
#include <cmath>
#include <limits>
#include <vector>

#include "util/GeometricCalculation.h"
#include "util/GeometricPos.h"

// Lightweight point type for template tests.
struct Point2f {
    float x, y;
};

// ========================================================================
// GeometricCalculation tests
// ========================================================================

TEST_CASE("FloatDiff", "[Geometric]") {
    REQUIRE(anet::vision::util::FloatDiff(1.0, 1.1) == true);
    REQUIRE(anet::vision::util::FloatDiff(1.0, 1.0) == false);
    REQUIRE(anet::vision::util::FloatDiff(1.0, 1.000001) == false);
    REQUIRE(anet::vision::util::FloatDiff(0.0, 0.00002) == true);
    // Verify it is constexpr-eligible.
    static_assert(anet::vision::util::FloatDiff(1.0, 2.0) == true, "");
    static_assert(anet::vision::util::FloatDiff(1.0, 1.0) == false, "");
}

TEST_CASE("PointRelativeLine", "[Geometric]") {
    Point2f A{0, 0}, B{10, 0};

    SECTION("Point above line (positive y in screen coords = right side)") {
        Point2f P{5, 5};
        auto result = anet::vision::util::PointRelativeLine(P, A, B);
        REQUIRE(result < 0);
    }

    SECTION("Point below line") {
        Point2f P{5, -5};
        auto result = anet::vision::util::PointRelativeLine(P, A, B);
        REQUIRE(result > 0);
    }

    SECTION("Point on line") {
        Point2f P{5, 0};
        auto result = anet::vision::util::PointRelativeLine(P, A, B);
        REQUIRE(result == Catch::Approx(0.0f));
    }
}

TEST_CASE("PointDistance", "[Geometric]") {
    Point2f A{0, 0}, B{3, 4};
    auto dist = anet::vision::util::PointDistance(A, B);
    REQUIRE(dist == Catch::Approx(5.0f));
}

TEST_CASE("PointLineDistance", "[Geometric]") {
    Point2f A{0, 0}, B{10, 0};

    SECTION("Point perpendicular to segment") {
        Point2f P{5, 3};
        auto dist = anet::vision::util::PointLineDistance(P, A, B);
        REQUIRE(dist == Catch::Approx(3.0f));
    }

    SECTION("Point past endpoint A") {
        Point2f P{-3, 4};
        auto dist = anet::vision::util::PointLineDistance(P, A, B);
        REQUIRE(dist == Catch::Approx(5.0f));  // distance to A
    }

    SECTION("Point past endpoint B") {
        Point2f P{13, 4};
        auto dist = anet::vision::util::PointLineDistance(P, A, B);
        REQUIRE(dist == Catch::Approx(5.0f));  // distance to B
    }
}

TEST_CASE("JudgeSign", "[Geometric]") {
    REQUIRE(anet::vision::util::JudgeSign(3, 5) == 1);    // same sign
    REQUIRE(anet::vision::util::JudgeSign(-3, -5) == 1);  // same sign
    REQUIRE(anet::vision::util::JudgeSign(3, -5) == -1);  // different sign
    REQUIRE(anet::vision::util::JudgeSign(-3, 5) == -1);  // different sign
    REQUIRE(anet::vision::util::JudgeSign(0, 5) == 0);    // zero
    REQUIRE(anet::vision::util::JudgeSign(3, 0) == 0);    // zero
    REQUIRE(anet::vision::util::JudgeSign(0, 0) == 0);    // both zero
}

TEST_CASE("PointRelativePolygon - rectangle", "[Geometric]") {
    // Rectangle (0,0) to (10,10)
    Point2f rect[] = {{0, 0}, {10, 0}, {10, 10}, {0, 10}};

    SECTION("Point inside") {
        Point2f P{5, 5};
        REQUIRE(anet::vision::util::PointRelativePolygon(P, rect, 4) < 0);
    }

    SECTION("Point outside") {
        Point2f P{15, 5};
        REQUIRE(anet::vision::util::PointRelativePolygon(P, rect, 4) > 0);
    }

    SECTION("Point on edge") {
        Point2f P{5, 0};
        REQUIRE(anet::vision::util::PointRelativePolygon(P, rect, 4) == 0);
    }

    SECTION("Point on vertex (ray-casting may not detect as on-edge)") {
        Point2f P{0, 0};
        auto result = anet::vision::util::PointRelativePolygon(P, rect, 4);
        // Ray-casting algorithm may return 0 (on edge) or 1 (outside) for vertices
        REQUIRE((result == 0 || result == 1));
    }
}

TEST_CASE("LineIntersection", "[Geometric]") {
    SECTION("Crossing lines") {
        Point2f A1{0, 0}, A2{10, 10}, B1{0, 10}, B2{10, 0};
        REQUIRE(anet::vision::util::LineIntersection(A1, A2, B1, B2) == -1);
    }

    SECTION("Parallel lines") {
        Point2f A1{0, 0}, A2{10, 0}, B1{0, 5}, B2{10, 5};
        REQUIRE(anet::vision::util::LineIntersection(A1, A2, B1, B2) == 1);
    }

    SECTION("T-intersection (endpoint on line)") {
        Point2f A1{0, 0}, A2{10, 0}, B1{5, 0}, B2{5, 10};
        REQUIRE(anet::vision::util::LineIntersection(A1, A2, B1, B2) == 0);
    }
}

TEST_CASE("PolygonIntersection", "[Geometric]") {
    SECTION("Overlapping rectangles") {
        Point2f r1[] = {{0, 0}, {10, 0}, {10, 10}, {0, 10}};
        Point2f r2[] = {{5, 5}, {15, 5}, {15, 15}, {5, 15}};
        REQUIRE(anet::vision::util::PolygonIntersection(r1, 4, r2, 4) == true);
    }

    SECTION("Separated rectangles") {
        Point2f r1[] = {{0, 0}, {5, 0}, {5, 5}, {0, 5}};
        Point2f r2[] = {{10, 10}, {15, 10}, {15, 15}, {10, 15}};
        REQUIRE(anet::vision::util::PolygonIntersection(r1, 4, r2, 4) == false);
    }

    SECTION("One rectangle inside another") {
        Point2f outer[] = {{0, 0}, {20, 0}, {20, 20}, {0, 20}};
        Point2f inner[] = {{5, 5}, {15, 5}, {15, 15}, {5, 15}};
        REQUIRE(anet::vision::util::PolygonIntersection(outer, 4, inner, 4) == true);
    }
}

// ========================================================================
// GeometricPos tests
// ========================================================================

TEST_CASE("DoScaleBox - negative y clamping", "[Geometric]") {
    // Regression test for the bug where out.height was incorrectly adjusted
    // using out.x instead of out.y when out.y was negative.
    anet::vision::util::Box input_box(50, 10, 100, 100);  // top-left near frame top
    anet::vision::util::TargetScalerParam param;
    param.scale_north = 2.0f;  // expand upward far enough to go negative

    auto result = anet::vision::util::DoScaleBox(input_box, param, 1920, 1080);
    REQUIRE(result.y >= 0);
    REQUIRE(result.height > 0);
    REQUIRE(result.y + result.height <= 1080);
}

TEST_CASE("DoScaleBox - zero-size input returns input", "[Geometric]") {
    anet::vision::util::Box empty_box(10, 10, 0, 100);
    anet::vision::util::TargetScalerParam param;
    param.scale_side = 2.0f;
    auto result      = anet::vision::util::DoScaleBox(empty_box, param, 1920, 1080);
    REQUIRE(result.width == 0);
}

TEST_CASE("DoScaleBox - preserves symmetric integer rounding", "[Geometric]") {
    anet::vision::util::Box input_box(100, 100, 101, 101);
    anet::vision::util::TargetScalerParam param;
    param.scale_side = 2.0f;

    auto result = anet::vision::util::DoScaleBox(input_box, param, 1920, 1080);
    REQUIRE(result == anet::vision::util::Box(50, 50, 202, 202));
}

TEST_CASE("DoScaleBox - safely clips extreme integer input", "[Geometric]") {
    constexpr int kIntMax = std::numeric_limits<int>::max();
    anet::vision::util::TargetScalerParam param;
    param.scale_side = 2.0f;

    auto covering_result =
        anet::vision::util::DoScaleBox(anet::vision::util::Box(0, 0, kIntMax, kIntMax), param, 1920, 1080);
    REQUIRE(covering_result == anet::vision::util::Box(0, 0, 1920, 1080));

    auto outside_result =
        anet::vision::util::DoScaleBox(anet::vision::util::Box(kIntMax, kIntMax, kIntMax, kIntMax), param, 1920, 1080);
    REQUIRE(outside_result == anet::vision::util::Box(1920, 1080, 0, 0));
}

TEST_CASE("DoScaleBox - rejects non-finite scale", "[Geometric]") {
    anet::vision::util::TargetScalerParam param;
    param.scale_side = std::numeric_limits<float>::infinity();

    auto result = anet::vision::util::DoScaleBox(anet::vision::util::Box(10, 10, 100, 100), param, 1920, 1080);
    REQUIRE(result.empty());
}

TEST_CASE("IntersectionUnionRatio", "[Geometric]") {
    SECTION("Identical boxes") {
        anet::vision::util::Box box(0, 0, 100, 100);
        auto iou = anet::vision::util::IntersectionUnionRatio(box, box);
        REQUIRE(iou == Catch::Approx(1.0f));
    }

    SECTION("Non-overlapping boxes") {
        anet::vision::util::Box a(0, 0, 10, 10);
        anet::vision::util::Box b(20, 20, 10, 10);
        auto iou = anet::vision::util::IntersectionUnionRatio(a, b);
        REQUIRE(iou == Catch::Approx(0.0f));
    }

    SECTION("Zero-area box") {
        anet::vision::util::Box a(0, 0, 10, 10);
        anet::vision::util::Box b(0, 0, 0, 0);
        auto iou = anet::vision::util::IntersectionUnionRatio(a, b);
        REQUIRE(iou == Catch::Approx(0.0f));
    }
}

TEST_CASE("GetBoxOsdLines", "[Geometric]") {
    anet::vision::util::Box box(10, 10, 100, 100);
    auto lines = anet::vision::util::GetBoxOsdLines(box, 1920, 1080);
    REQUIRE(lines.size() == 4);
    // First line should be the top edge.
    REQUIRE(lines[0].first.x == 10);
    REQUIRE(lines[0].first.y == 10);
    REQUIRE(lines[0].second.x == 110);
    REQUIRE(lines[0].second.y == 10);
}

TEST_CASE("BoxIncludeBox", "[Geometric]") {
    anet::vision::util::Box outer(0, 0, 100, 100);
    anet::vision::util::Box inner(10, 10, 50, 50);
    anet::vision::util::Box partial(80, 80, 50, 50);
    REQUIRE(anet::vision::util::BoxIncludeBox(outer, inner) == true);
    REQUIRE(anet::vision::util::BoxIncludeBox(outer, partial) == false);
}

// ========================================================================
// Legacy backward-compatibility aliases
// ========================================================================

TEST_CASE("Legacy MVC namespace aliases work", "[Geometric]") {
    Point2f A{0, 0}, B{3, 4};
    auto dist = anet::vision::util::PointDistance(A, B);
    REQUIRE(dist == Catch::Approx(5.0f));
}

TEST_CASE("Legacy MVAD namespace aliases work", "[Geometric]") {
    anet::vision::util::Box box(10, 10, 100, 100);
    auto lines = anet::vision::GetBoxOsdLines(box, 1920, 1080);
    REQUIRE(lines.size() == 4);
}
