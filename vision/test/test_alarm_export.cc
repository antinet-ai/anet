// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on

#include <sstream>

#include "mock/MockAlgorithmService.h"
#include "service/event/AlarmExport.h"
#include "util/DateTimeFormat.h"
#include "util/dto/EventMsgTypes.h"

using namespace anet::vision;
using trompeloeil::_;

TEST_CASE("Alarm export: behavior CSV escapes quotes inside text fields", "[alarm-export]") {
    test::MockAlgorithmService algorithms;
    REQUIRE_CALL(algorithms, GetAlgorithmName(_)).RETURN("Alarm \"type\"");

    MsgEventUnit event;
    event.timestamp    = util::DateTime("2026-09-28 12:00:00").ToTimeStamp() * 1000;
    event.fullPicture  = "/image \"1\".jpg";
    event.channelName  = "Hall \"east gate\",entrance";
    event.areaName     = "Area \"A\"\nsecond line";
    event.reportStatus = 0;

    std::ostringstream csv;
    WriteCsvRowBehavior(csv, event, "http://localhost", 1, algorithms);

    REQUIRE(csv.str() ==
            "\"1\t\",\"http://localhost/image \"\"1\"\".jpg\t\",\"Alarm \"\"type\"\"\t\","
            "\"Hall \"\"east gate\"\",entrance\t\",\"Area \"\"A\"\"\nsecond line\t\","
            "\"2026-09-28 12:00:00\t\",\"Not Uploaded\t\",\"\t\"\n");
}

TEST_CASE("Alarm export: recognition CSV escapes quotes inside text fields", "[alarm-export]") {
    test::MockAlgorithmService algorithms;
    REQUIRE_CALL(algorithms, GetAlgorithmName(_)).RETURN("Face \"recognition\"");

    MsgEventUnit event;
    event.timestamp       = util::DateTime("2026-09-28 12:00:00").ToTimeStamp() * 1000;
    event.detectedPicture = "/capture \"1\".jpg";
    event.fullPicture     = "/full \"2\".jpg";
    event.channelName     = "Channel \"east\"";
    event.reportStatus    = 1;
    event.property        = R"json({"recognition":{
        "LibImage":"/library \"3\".jpg", "matchLibName":"Staff \"library\"",
        "matchDegree":0.5, "matchName":"Jane \"Q\",Doe", "personCode":"ID\"001\""
    }})json";

    std::ostringstream csv;
    WriteCsvRowRecognize(csv, event, "http://localhost", 2, algorithms);

    REQUIRE(csv.str() ==
            "\"2\t\",\"Face \"\"recognition\"\"\t\",\"http://localhost/capture \"\"1\"\".jpg\t\","
            "\"http://localhost/library \"\"3\"\".jpg\t\",\"http://localhost/full \"\"2\"\".jpg\t\","
            "\"Staff \"\"library\"\"\t\",\"0.5\t\",\"Jane \"\"Q\"\",Doe\t\",\"ID\"\"001\"\"\t\","
            "\"Channel \"\"east\"\"\t\",\"2026-09-28 12:00:00\t\",\"Uploaded\t\",\"\t\"\n");
}

TEST_CASE("Alarm export: plain and empty text fields retain their CSV representation", "[alarm-export]") {
    test::MockAlgorithmService algorithms;
    REQUIRE_CALL(algorithms, GetAlgorithmName(_)).RETURN("Alarm");

    MsgEventUnit event;
    event.timestamp    = util::DateTime("2026-09-28 12:00:00").ToTimeStamp() * 1000;
    event.channelName  = "Hall";
    event.reportStatus = 0;

    std::ostringstream csv;
    WriteCsvRowBehavior(csv, event, "http://localhost", 1, algorithms);

    REQUIRE(csv.str() ==
            "\"1\t\",\"\t\",\"Alarm\t\",\"Hall\t\",\"\t\","
            "\"2026-09-28 12:00:00\t\",\"Not Uploaded\t\",\"\t\"\n");
}
