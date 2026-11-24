// VehicleDict — Vehicle Dict implementation.

#include "util/VehicleDict.h"

#include "util/AiTypes.h"

namespace anet::vision {

namespace {

    // Helper to build a key-value entry concisely
    MsgDynamicKeyValue MakeKV(const std::string& key, const std::string& value) {
        MsgDynamicKeyValue el;
        el.key   = key;
        el.value = value;
        return el;
    }

    MsgDynamicKeyValue MakeKV(const std::string& key, int value) {
        return MakeKV(key, std::to_string(value));
    }

}  // namespace

std::vector<MsgDynamicKeyValue> DictVehicleColor() {
    return {
        MakeKV("Black", static_cast<int>(GBVehicleColorType::kBlack)),
        MakeKV("White", static_cast<int>(GBVehicleColorType::kWhite)),
        MakeKV("Gray", static_cast<int>(GBVehicleColorType::kGray)),
        MakeKV("Red", static_cast<int>(GBVehicleColorType::kRed)),
        MakeKV("Blue", static_cast<int>(GBVehicleColorType::kBlue)),
        MakeKV("Yellow", static_cast<int>(GBVehicleColorType::kYellow)),
        MakeKV("Orange", static_cast<int>(GBVehicleColorType::kOrange)),
        MakeKV("Brown", static_cast<int>(GBVehicleColorType::kBrown)),
        MakeKV("Green", static_cast<int>(GBVehicleColorType::kGreen)),
        MakeKV("Purple", static_cast<int>(GBVehicleColorType::kPurple)),
        MakeKV("Cyan", static_cast<int>(GBVehicleColorType::kCyan)),
        MakeKV("Pink", static_cast<int>(GBVehicleColorType::kPink)),
        MakeKV("Mixed color", static_cast<int>(GBVehicleColorType::kMixColor)),
        MakeKV("Multiple vehicles", static_cast<int>(GBVehicleColorType::kMultiCar)),
        MakeKV("Undetermined", static_cast<int>(GBVehicleColorType::kColorPoorQuality)),
        MakeKV("Other", static_cast<int>(GBVehicleColorType::kOther)),
    };
}

std::vector<MsgDynamicKeyValue> DictVehiclePlateColor() {
    return {
        MakeKV("Blue", "5"), MakeKV("Green", "9"), MakeKV("Yellow", "6"),
        MakeKV("White", "2"), MakeKV("Black", "1"),
    };
}

std::vector<MsgDynamicKeyValue> DictVehicleClass() {
    return {
        MakeKV("Sedan", "K33"),         MakeKV("SUV", "K32"),       MakeKV("Bus", "K20"),
        MakeKV("Van", "K40"),       MakeKV("Truck", "H"),           MakeKV("Special-purpose vehicle", "Z"),
        MakeKV("Coal truck type 1", "Z501"), MakeKV("Coal truck type 2", "Z502"), MakeKV("Coal truck type 3", "Z503"),
        MakeKV("Electric tricycle", "N"),     MakeKV("Motorcycle", "M"),         MakeKV("Other", "X"),
    };
}

std::vector<MsgDynamicKeyValue> DictVehicleOrientation() {
    return {
        MakeKV("Front", "1"),
        MakeKV("Rear", "2"),
        MakeKV("Side", "3"),
        MakeKV("Undetermined", "9"),
    };
}

}  // namespace anet::vision
