// Action code constants — algorithm/action identifiers shared across layers.
// Canonical location: util/dto/ActionCodes.h
//
// These constants define the unique IDs and display names for all atomic,
// business, and picture algorithm actions in the pipeline system.
// Both service and flow layers reference these identifiers.

#pragma once

#include <string_view>

namespace anet::vision {

// ── Video atomic actions ──
inline constexpr std::string_view AADetect_Code         = "AA_00001";
inline constexpr std::string_view AADetect_Name         = "Object Detection";
inline constexpr std::string_view AATrack_Code          = "AA_00003";
inline constexpr std::string_view AATrack_Name          = "Tracking";
inline constexpr std::string_view AAClassify_Code       = "AA_00002";
inline constexpr std::string_view AAClassify_Name       = "Object Classification";
inline constexpr std::string_view AALandmark_Code       = "AA_00004";
inline constexpr std::string_view AALandmark_Name       = "Landmark";
inline constexpr std::string_view AARecognizer_Code     = "AA_00005";
inline constexpr std::string_view AARecognizer_Name     = "Feature Extraction";
inline constexpr std::string_view AAPersonFace_Code     = "AA_00006";
inline constexpr std::string_view AAPersonFace_Name     = "Body and face detection";
inline constexpr std::string_view AAFilter_Code         = "AA_00007";
inline constexpr std::string_view AAFilter_Name         = "Filtering";
inline constexpr std::string_view AACluster_Code        = "AA_00008";
inline constexpr std::string_view AACluster_Name        = "Clustering";
inline constexpr std::string_view AAFightClassify_Code  = "AA_00009";
inline constexpr std::string_view AAFightClassify_Name  = "Fight classification";
inline constexpr std::string_view AAVideoDiagnosis_Code = "AA_00010";
inline constexpr std::string_view AAVideoDiagnosis_Name = "Video diagnosis";

inline constexpr std::string_view AAOcr_Code = "AA_00011";
inline constexpr std::string_view AAOcr_Name = "Text Recognition";

inline constexpr std::string_view AAIrCheck_Code = "AA_00012";
inline constexpr std::string_view AAIrCheck_Name = "Image color mode";

// ── Large model actions ──
inline constexpr std::string_view DADinoDetect_Code  = "DA_00001";
inline constexpr std::string_view DADinoDetect_Name  = "Detection VFM";
inline constexpr std::string_view DASam2Segment_Code = "DA_00002";
inline constexpr std::string_view DASam2Segment_Name = "Segmentation VFM";
inline constexpr std::string_view DAQwen3VL_Code     = "DA_00003";
inline constexpr std::string_view DAQwen3VL_Name     = "Vision-Language Model";

// ── Video classify variants ──
inline constexpr std::string_view AAClassifyGroup_Code   = "AA_10002";
inline constexpr std::string_view AAClassifyGroup_Name   = "Group classification";
inline constexpr std::string_view AAClassifyArea_Code    = "AA_20002";
inline constexpr std::string_view AAClassifyArea_Name    = "Area classification";
inline constexpr std::string_view AAClassifyAttr_Code    = "AA_30002";
inline constexpr std::string_view AAClassifyAttr_Name    = "Attribute classification";
inline constexpr std::string_view AAClassifyMultPic_Code = "AA_40002";
inline constexpr std::string_view AAClassifyMultPic_Name = "Camera movement classification";

// ── Video business actions ──
inline constexpr std::string_view BAStreamChannel_Code = "BA_00001";
inline constexpr std::string_view BAStreamChannel_Name = "Video Decode";
inline constexpr std::string_view BAStreamChannel_Desc = "ChannelAction";
inline constexpr std::string_view BAFilter_Code        = "BA_00002";
inline constexpr std::string_view BAFilter_Name        = "Category Filter";

inline constexpr std::string_view BALogicalJudgment_Code = "BA_90001";
inline constexpr std::string_view BALogicalJudgment_Name = "Target Eval";

inline constexpr std::string_view BAActionBranch_Code = "BA_90002";
inline constexpr std::string_view BAActionBranch_Name = "Branch judgment";

inline constexpr std::string_view BASensitivity_Code         = "BA_00003";
inline constexpr std::string_view BAFixCountSensitivity_Code = "BA_10003";
inline constexpr std::string_view BASensitivity_Name         = "Sensitivity (Timer)";
inline constexpr std::string_view BAFixCountSensitivity_Name = "Sensitivity (Counter)";

inline constexpr std::string_view BAPositiveSaveSensitivity_Code = "BA_20003";
inline constexpr std::string_view BAPositiveSaveSensitivity_Name = "Sensitivity calculation - report only when sensitivity fails throughout the period";

inline constexpr std::string_view BATaskAlarm_Code = "BA_00004";
inline constexpr std::string_view BATaskAlarm_Name = "Event Report";

inline constexpr std::string_view BATaskFaceAlarm_Code = "BA_10004";
inline constexpr std::string_view BATaskFaceAlarm_Name = "Behavior face comparison alarm";

inline constexpr std::string_view BATaskCollect_Code = "BA_10000";
inline constexpr std::string_view BATaskCollect_Name = "Collection";

inline constexpr std::string_view BAAreaAlarm_Code = "BA_00005";
inline constexpr std::string_view BAAreaAlarm_Name = "Region Alarm";

inline constexpr std::string_view BAFaceLogic_Code = "BA_00006";
inline constexpr std::string_view BAFaceLogic_Name = "Face capture logic";

inline constexpr std::string_view BAFriendDistance_Code = "BA_00007";
inline constexpr std::string_view BAFriendDistance_Name = "Teammate distance judgment";

inline constexpr std::string_view BAFilterLogic_Code = "BA_00008";
inline constexpr std::string_view BAFilterLogic_Name = "Filter state judgment";

inline constexpr std::string_view BAAssoTarget_Code = "BA_00009";
inline constexpr std::string_view BAAssoTarget_Name = "Target association";

inline constexpr std::string_view BATargetChooseBest_Code = "BA_00010";
inline constexpr std::string_view BATargetChooseBest_Name = "Best target selection";

inline constexpr std::string_view GADetectTrack_Code = "GA001";
inline constexpr std::string_view GADetectTrack_Name = "Combined detection and tracking";

// ── Picture atomic actions ──
inline constexpr std::string_view PADetect_Code = "PA_00001";
inline constexpr std::string_view PADetect_Name = "Object Detection";

inline constexpr std::string_view PAClassify_Code = "PA_00002";
inline constexpr std::string_view PAClassify_Name = "Object Classification";

inline constexpr std::string_view PALandmark_Code = "PA_00004";
inline constexpr std::string_view PALandmark_Name = "Image Landmarks";

inline constexpr std::string_view PARecognizer_Code = "PA_00005";
inline constexpr std::string_view PARecognizer_Name = "Feature Extraction";

inline constexpr std::string_view PALogicalJudgment_Code = "PB_90001";
inline constexpr std::string_view PALogicalJudgment_Name = "Image Target Rule";

inline constexpr std::string_view PAOcr_Code           = "PA_00011";
inline constexpr std::string_view PAFilter_Code        = "PB_00002";
inline constexpr std::string_view PAOutput_Code        = "PB_00004";
inline constexpr std::string_view PAPairMatch_Code     = "PB_00007";
inline constexpr std::string_view PAMatch_Code         = "PB_00006";
inline constexpr std::string_view PAImageJudgment_Code = "PB_90003";
inline constexpr std::string_view PABranch_Code        = "PB_90002";

inline constexpr std::string_view PDADino_Code    = "PDA_00001";
inline constexpr std::string_view PDASam_Code     = "PDA_00002";
inline constexpr std::string_view PDAQwen3VL_Code = "PDA_00003";

}  // namespace anet::vision
