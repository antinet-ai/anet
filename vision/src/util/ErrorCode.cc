// ErrorCode — Segmented error codes. E.g. generic error codes are 0x0-0x10000. Other types ...

#include "util/ErrorCode.h"

namespace anet::vision::util {

template <typename T = void>
std::string Translate(const std::string& str) {
    return str;
}

template <>
inline std::string Translate<void>(const std::string& str) {
    return str;
}

struct ErrorCategory : public std::error_category {
    const char* name() const noexcept override;
    std::string message(int) const override;
};

namespace {
    const ErrorCategory& GetErrorCategory() {
        static ErrorCategory cate{};
        return cate;
    }
}  // namespace

std::error_condition make_error_condition(anet::vision::util::ErrorEnum code) {
    return {static_cast<int>(code), GetErrorCategory()};
}

const char* ErrorCategory::name() const noexcept {
    return "VISION Error";
}

#define CaseStr(X, Y)                                                                                        \
    case anet::vision::util::ErrorEnum::X:                                                                          \
        return Translate<anet::vision::util::ErrorEnum>(Y)

#define Case(X) CaseStr(X, #X)

std::string ErrorCategory::message(int code) const {
    switch (static_cast<anet::vision::util::ErrorEnum>(code)) {
        CaseStr(Success, "Success");
        CaseStr(NotImplement, "Interface not implemented");
        CaseStr(Created, "Target already created");
        CaseStr(NotCreated, "Target not created");
        CaseStr(NotInit, "Target not initialized");
        CaseStr(Failed, "Failed");
        CaseStr(TimeSyncFailed, "Time synchronization failed");
        CaseStr(TaskCreateFailed, "Task creation failed");
        CaseStr(ResourceLimit, "Insufficient resources");
        CaseStr(CreateToManyTimes, "Task re-creation failed");
        CaseStr(SysErr, "System error");
        CaseStr(NoMem, "Not enough memory");
        CaseStr(InValidMem, "Invalid memory");
        CaseStr(InvalidParam, "Invalid parameter");
        CaseStr(MandatoryParamMiss, "Required parameter missing");
        CaseStr(FileOpenFailed, "Failed to open file");
        CaseStr(FileNotOpened, "File read before it was opened");
        CaseStr(FileNotExist, "File does not exist");
        CaseStr(FileNotSupport, "File not supported");
        CaseStr(FileSizeSmall, "File is too small");
        CaseStr(FileSizeBig, "File is too large");
        CaseStr(FileDecryptFailed, "File decryption failed");
        CaseStr(FileAnalysisFailed, "File parsing failed");
        CaseStr(LicenseDeviceNotMatch, "License file does not match");
        CaseStr(ParameterException, "Parameter error");
        CaseStr(ParameterLenError, "Invalid parameter length");
        CaseStr(AlgProcessException, "Flow not supported");
        CaseStr(InvalidImage, "Input image is invalid or empty");
        CaseStr(FlowDataNull, "Action flow data is empty");
        CaseStr(FlowDataInvalid, "Action flow data is invalid");
        CaseStr(FrameDataInvalid, "Frame data is invalid");
        CaseStr(FlowDataInputInvalid, "Action flow input data is invalid");
        CaseStr(ServiceNotInit, "Service not started");
        CaseStr(DependServiceNotInit, "Dependent service not started");
        CaseStr(DependLibEmpty, "Dependent library is empty");
        CaseStr(FaceLibraryNotConfigured, "No face library is set. Select a face group first.");
        CaseStr(PicturePairInputRequired, "Two-image comparison needs both image A and image B");
        CaseStr(PicturePairUnexpectedReference, "This scene accepts a single image only. Choose a two-image comparison scene.");
        CaseStr(PicturePairNoTarget, "No qualifying target in the image. Check the image content, size and quality thresholds.");
        CaseStr(PicturePairMultipleTargets, "The image has more than one qualifying target. Use an image with exactly one target.");
        CaseStr(PicturePairInvalidFeature, "Image features are invalid or have mismatched dimensions, so they cannot be compared");
        CaseStr(PicturePairInvalidCalibration, "The feature model score configuration is invalid, so the images cannot be compared");
        CaseStr(BodyLibraryNotConfigured, "No workwear library is set. Select a workwear group first.");
        CaseStr(PersonLibNotEmpty, "Cannot delete the workwear library: workwear photos are bound to it");
        CaseStr(NotSupport, "Not supported by the system");
        CaseStr(FileMoveFailed, "Failed to move file");
        CaseStr(UpgradeFileVerifyFailed, "Upgrade package verification failed");
        CaseStr(UpgradeFileChipType, "Upgrade package chip type is wrong");
        CaseStr(UpgradeFileNotMatch, "Upgrade package information does not match");
        CaseStr(UpgradeFileVersion, "Upgrade package version does not match");
        CaseStr(UpgradeHaveTasks, "An upgrade task is already running");
        CaseStr(UpLoadDataEmpty, "Uploaded data is empty");
        CaseStr(FileTypeParamEmpty, "Uploaded file type is empty");
        CaseStr(IpProbeFailed, "IP probe failed");
        CaseStr(MaxCountLimit, "Maximum count reached");
        CaseStr(NoSuchId, "ID not found");
        CaseStr(ExistedId, "Duplicate ID");
        CaseStr(ExistedName, "Duplicate name");
        CaseStr(FaceLibNotEmpty, "The face library is not empty and cannot be deleted");
        CaseStr(FaceLibCountOverFlow, "Face library count limit reached");
        CaseStr(DebugQuit, "Test exit");
        CaseStr(InterfaceNotSupport, "Interface not supported");
        CaseStr(PersonLibOverflow, "Workwear photo limit reached for this library");
        CaseStr(ArticlesReidLibNotEmpty, "Cannot delete the item library: item photos are bound to it");
        CaseStr(PersonInAllLibOverflow, "Total workwear photo limit across all libraries reached");
        CaseStr(PersonPicTargetOverflow, "More than one workwear target in a single photo");
        CaseStr(PersonNotDetected, "No workwear detected on a person in the photo");
        CaseStr(PersonPicSizeIllegal, "Workwear photo resolution is not acceptable");
        CaseStr(PersonPicQualityIllegal, "Workwear photo quality is not acceptable");
        CaseStr(DecodeFailed, "Image decoding failed");
        CaseStr(EncodeFailed, "Encoding channel limit exceeded");
        CaseStr(UnknownOperation, "Wrong operation type");

        CaseStr(AuthFailed, "Authentication failed");
        CaseStr(LoginFailed, "Login failed");
        CaseStr(NotLogin, "Not logged in");
        CaseStr(OldPasswdWrong, "Old password is wrong");
        CaseStr(LoginFrequence, "Too many login attempts");
        CaseStr(UnZipFileFailed, "Failed to extract file");
        CaseStr(ModelFileName, "Wrong model file name");
        CaseStr(ModelFileLack, "Model file missing");
        CaseStr(ModelFileAnalysis, "Model file parsing error");
        CaseStr(ModelFileNotMatch, "Model file does not match");
        CaseStr(ModelFilePlatform, "Model file does not fit this platform");
        CaseStr(IDNotExist, "Configuration does not exist");
        CaseStr(IDExist, "Configuration already exists and cannot be added again");
        CaseStr(TimeTemplateNotExist, "Time template does not exist and cannot be set");
        CaseStr(TimeTemplateInUse, "Time template is in use and cannot be deleted");
        CaseStr(TimeTemplateCountLimit, "Time template count exceeds the limit");
        CaseStr(DefaultCantBeDelete, "The default cannot be deleted");
        CaseStr(DefaultCantBeUpdate, "The default cannot be modified");
        CaseStr(DefaultCantBeExport, "The default cannot be exported");
        CaseStr(CameraNotExist, "Camera does not exist");
        CaseStr(CameraNotOnline, "Camera is offline");
        CaseStr(CameraCountLimit, "Camera count limit reached");
        CaseStr(TaskNotExist, "Task does not exist");
        CaseStr(AlgorithmNotExist, "Algorithm does not exist");
        CaseStr(AlgorithmInUse, "The algorithm is in use and cannot be deleted. Remove it from its tasks first.");
        CaseStr(TaskTooMuch, "Too many tasks on the channel");
        CaseStr(TooMuchAreas, "Too many areas");
        CaseStr(LackArea, "Area missing");
        CaseStr(DatabaseFailed, "Database operation failed");
        CaseStr(MvDebugModel, "Debug mode: cannot respond to normal messages");
        CaseStr(RefusedUntilLaterSpec, "Refused until a later spec hardens this feature");

        CaseStr(ActionReady, "Action initialized but not started");
        CaseStr(ActionStart, "Action started");
        CaseStr(ActionStop, "Action stopped");

        CaseStr(VideoResolutionNotSupport, "Video resolution not supported");
        CaseStr(VideoFormatNotSupport, "Video format not supported");

        CaseStr(DemuxOpenInvalidUrl, "Invalid stream URL");
        CaseStr(DemuxOpenStreamFail, "Failed to open the stream");
        CaseStr(DemuxOpenStreamUnauthorized, "Stream authentication failed");
        CaseStr(DemuxFindStreamFail, "Failed to find the stream");
        CaseStr(DemuxFindVideoStreamFail, "Failed to find the stream");
        CaseStr(DemuxInitBsfcFail, "Failed to find the stream");
        CaseStr(DemuxGetStreamFail, "Failed to find the stream");
        CaseStr(DemuxStreamStart, "Stream pulling started");
        CaseStr(DemuxStreamClosed, "Stream pulling ended");
        CaseStr(DemuxReadStreamFail, "Failed to read the stream");
        CaseStr(DemuxNoData, "No data from the stream");
        CaseStr(DecoderColorConvertFailed, "Image color conversion failed");
        CaseStr(DecoderResizePaddingFailed, "Image padding failed");
        CaseStr(DecoderFrameFailed, "Failed to decode frame data");
        CaseStr(LiveStreamPublishFailed, "Live preview publishing failed");
        CaseStr(LiveStreamReadyTimeout, "Live preview first frame timed out");
        CaseStr(LiveStreamStopped, "Live preview stopped");

        CaseStr(ImageDecodeFailed, "Image decoding failed");
        CaseStr(ImageDownloadFailed, "Image download failed");
        CaseStr(ImageResolutionInvalid, "Invalid image resolution");
        CaseStr(ImageContentSizeInvalid, "Invalid image content size");
        CaseStr(ImageContentDecryptionFailed, "Image content decryption failed");
        CaseStr(ImageChannelCountInvalid, "Invalid image channel count");
        CaseStr(ImageReadFailed, "Failed to read the photo");
        CaseStr(ImageCatchFailed, "Failed to capture a photo from the channel");
        CaseStr(ImageEncodeFailed, "Image encoding failed");

        CaseStr(FaceIsNotInTheMiddle, "The face must be in the middle of the photo");
        CaseStr(FaceIsTooSmall, "The face is smaller than 120x120 pixels. Upload again.");
        CaseStr(FaceIsIncomplete, "The face extends past the image edge");
        CaseStr(QualityNotEnough, "Quality score is below 80. Upload again.");
        CaseStr(GetFeatureFailed, "Feature extraction failed");
        CaseStr(InternalError, "Internal error. Try again.");
        CaseStr(NoFaceDetected, "No face detected. Upload again.");

        CaseStr(ArticlesReidLibCountOverFlow, "Item library count limit reached");
        CaseStr(ArticlesReidPicSizeIllegal, "Item photo resolution is not acceptable");
        CaseStr(ArticlesReidLibOverflow, "Item photo limit reached for this library");
        CaseStr(ArticlesReidInAllLibOverflow, "Total item photo limit across all libraries reached");
        CaseStr(ArticlesReidElementNotEmpty, "Item element cannot be empty");

        CaseStr(StrategyNotExist, "Peripheral orchestration strategy does not exist");

        CaseStr(NoAuthService, "Service not licensed");
        CaseStr(AuthExpiredService, "Service license expired");
        CaseStr(AuthServiceCountLimit, "Not enough licenses");
        CaseStr(AuthServiceFileAnalysisFailed, "License file parsing failed");

        CaseStr(AI_FAILED, "AI error");
        CaseStr(AI_INST_CREATED, "AI instance already created");
        CaseStr(AI_INST_CREATEFAILED, "AI instance creation failed");
        CaseStr(AI_INST_NOTCREATED, "AI instance not created");
        CaseStr(AI_INIT_PARAMERR, "AI initialization parameter error");
        CaseStr(AI_DETECT_FAILED, "AI detection error");
        CaseStr(AI_CLASSIFY_FAILED, "AI classification error");
        CaseStr(AI_LANDMARK_FAILED, "AI landmark error");
        CaseStr(AI_FEATURE_FAILED, "AI feature extraction error");
        CaseStr(AI_TRACK_FAILED, "AI tracking error");
        CaseStr(AI_TRACK_PARAM_INVALID, "AI tracking error");
        CaseStr(AI_FORWARD_FAILED, "AI inference error");
        CaseStr(AI_PARSE_OUTPUT_FAILED, "AI result parsing error");

        CaseStr(OperationNotSupport, "Operation not supported");
        CaseStr(ExistedPersonSerialNumber, "Duplicate person ID");
        CaseStr(PolygonIntersection, "Polygons intersect");
        CaseStr(VcpCheckFailed, "Remote upgrade version check failed");
        CaseStr(AuthApiCallFailed, "License platform API call failed");
        CaseStr(AuthSignVerifyFailed, "Signature verification failed");
        CaseStr(AuthQueryFailed, "Algorithm licensing failed");
        CaseStr(AuthServiceFailed, "Service licensing failed");
        CaseStr(AuthPlatFailed, "Licensing failed (wrong license code, insufficient balance or similar)");
        CaseStr(AuthEmpty, "License service is empty");

        CaseStr(ActionAlgNotExist, "Orchestration algorithm does not exist");
        CaseStr(ActionAlgDownLoadFailed, "Orchestration algorithm download failed");
        CaseStr(ActionAlgGetAtomicCodeList, "Failed to get the atomic algorithm list for the orchestration algorithm");
        CaseStr(ActionAlgCreateFailed, "Orchestration algorithm creation failed");
        CaseStr(ActionAlgLoadFailed, "Orchestration algorithm loading failed");
        CaseStr(ActionFailed, "Algorithm orchestration failed");
        CaseStr(ActionAlgArrangeConfigFail, "Failed to read the algorithm configuration");
        default:
            break;
    }
    return {};
}

#define CaseName(X)                                                                                          \
    case anet::vision::util::ErrorEnum::X:                                                                          \
        return #X

std::string ErrorEnumName(ErrorEnum code) {
    switch (code) {
        CaseName(Success);
        CaseName(NotImplement);
        CaseName(Created);
        CaseName(NotCreated);
        CaseName(NotInit);
        CaseName(Failed);
        CaseName(TimeSyncFailed);
        CaseName(TaskCreateFailed);
        CaseName(ResourceLimit);
        CaseName(CreateToManyTimes);
        CaseName(SysErr);
        CaseName(NoMem);
        CaseName(InValidMem);
        CaseName(InvalidParam);
        CaseName(MandatoryParamMiss);
        CaseName(FileOpenFailed);
        CaseName(FileNotOpened);
        CaseName(FileNotExist);
        CaseName(FileNotSupport);
        CaseName(FileSizeSmall);
        CaseName(FileSizeBig);
        CaseName(FileAnalysisFailed);
        CaseName(FileDecryptFailed);
        CaseName(LicenseDeviceNotMatch);
        CaseName(ParameterException);
        CaseName(ParameterLenError);
        CaseName(AlgProcessException);
        CaseName(InvalidImage);
        CaseName(FlowDataNull);
        CaseName(FlowDataInvalid);
        CaseName(FrameDataInvalid);
        CaseName(FlowDataInputInvalid);
        CaseName(ServiceNotInit);
        CaseName(DependServiceNotInit);
        CaseName(DependLibEmpty);
        CaseName(FaceLibraryNotConfigured);
        CaseName(PicturePairInputRequired);
        CaseName(PicturePairUnexpectedReference);
        CaseName(PicturePairNoTarget);
        CaseName(PicturePairMultipleTargets);
        CaseName(PicturePairInvalidFeature);
        CaseName(PicturePairInvalidCalibration);
        CaseName(BodyLibraryNotConfigured);
        CaseName(PersonLibNotEmpty);
        CaseName(NotSupport);
        CaseName(FileMoveFailed);
        CaseName(UpgradeFileVerifyFailed);
        CaseName(UpgradeFileChipType);
        CaseName(UpgradeFileNotMatch);
        CaseName(UpgradeFileVersion);
        CaseName(UpgradeHaveTasks);
        CaseName(UpLoadDataEmpty);
        CaseName(FileTypeParamEmpty);
        CaseName(IpProbeFailed);
        CaseName(MaxCountLimit);
        CaseName(NoSuchId);
        CaseName(ExistedId);
        CaseName(ExistedName);
        CaseName(FaceLibNotEmpty);
        CaseName(FaceLibCountOverFlow);
        CaseName(DebugQuit);
        CaseName(InterfaceNotSupport);
        CaseName(ArticlesReidLibNotEmpty);
        CaseName(PersonLibOverflow);
        CaseName(PersonInAllLibOverflow);
        CaseName(PersonPicTargetOverflow);
        CaseName(PersonElementNotEmpty);
        CaseName(PersonNotDetected);
        CaseName(PersonPicQualityIllegal);
        CaseName(PersonPicSizeIllegal);
        CaseName(DecodeFailed);
        CaseName(EncodeFailed);
        CaseName(UnknownOperation);
        CaseName(AuthFailed);
        CaseName(LoginFailed);
        CaseName(NotLogin);
        CaseName(OldPasswdWrong);
        CaseName(LoginFrequence);
        CaseName(UnZipFileFailed);
        CaseName(ModelFileName);
        CaseName(ModelFileLack);
        CaseName(ModelFileAnalysis);
        CaseName(ModelFileNotMatch);
        CaseName(ModelFilePlatform);
        CaseName(IDNotExist);
        CaseName(IDExist);
        CaseName(TimeTemplateNotExist);
        CaseName(TimeTemplateInUse);
        CaseName(TimeTemplateCountLimit);
        CaseName(DefaultCantBeDelete);
        CaseName(DefaultCantBeUpdate);
        CaseName(DefaultCantBeExport);
        CaseName(CameraNotExist);
        CaseName(CameraNotOnline);
        CaseName(CameraCountLimit);
        CaseName(TaskNotExist);
        CaseName(AlgorithmNotExist);
        CaseName(AlgorithmInUse);
        CaseName(TaskTooMuch);
        CaseName(TooMuchAreas);
        CaseName(LackArea);
        CaseName(DatabaseFailed);
        CaseName(MvDebugModel);
        CaseName(RefusedUntilLaterSpec);
        CaseName(ActionReady);
        CaseName(ActionStart);
        CaseName(ActionStop);
        CaseName(VideoResolutionNotSupport);
        CaseName(VideoFormatNotSupport);
        CaseName(DemuxOpenInvalidUrl);
        CaseName(DemuxOpenStreamFail);
        CaseName(DemuxOpenStreamUnauthorized);
        CaseName(DemuxFindStreamFail);
        CaseName(DemuxFindVideoStreamFail);
        CaseName(DemuxInitBsfcFail);
        CaseName(DemuxGetStreamFail);
        CaseName(DemuxStreamStart);
        CaseName(DemuxStreamClosed);
        CaseName(DemuxReadStreamFail);
        CaseName(DemuxNoData);
        CaseName(DecoderColorConvertFailed);
        CaseName(DecoderResizePaddingFailed);
        CaseName(DecoderFrameFailed);
        CaseName(LiveStreamPublishFailed);
        CaseName(LiveStreamReadyTimeout);
        CaseName(LiveStreamStopped);
        CaseName(ImageDecodeFailed);
        CaseName(ImageDownloadFailed);
        CaseName(ImageResolutionInvalid);
        CaseName(ImageContentSizeInvalid);
        CaseName(ImageContentDecryptionFailed);
        CaseName(ImageChannelCountInvalid);
        CaseName(ImageReadFailed);
        CaseName(ImageCatchFailed);
        CaseName(ImageEncodeFailed);
        CaseName(FaceIsNotInTheMiddle);
        CaseName(FaceIsTooSmall);
        CaseName(FaceIsIncomplete);
        CaseName(QualityNotEnough);
        CaseName(GetFeatureFailed);
        CaseName(InternalError);
        CaseName(NoFaceDetected);
        CaseName(ArticlesReidLibCountOverFlow);
        CaseName(ArticlesReidLibOverflow);
        CaseName(ArticlesReidPicSizeIllegal);
        CaseName(ArticlesReidInAllLibOverflow);
        CaseName(ArticlesReidElementNotEmpty);
        CaseName(StrategyNotExist);
        CaseName(NoAuthService);
        CaseName(AuthExpiredService);
        CaseName(AuthServiceCountLimit);
        CaseName(AuthServiceFileAnalysisFailed);
        CaseName(AI_FAILED);
        CaseName(AI_INST_CREATED);
        CaseName(AI_INST_CREATEFAILED);
        CaseName(AI_INST_NOTCREATED);
        CaseName(AI_INIT_PARAMERR);
        CaseName(AI_DETECT_FAILED);
        CaseName(AI_CLASSIFY_FAILED);
        CaseName(AI_LANDMARK_FAILED);
        CaseName(AI_FEATURE_FAILED);
        CaseName(AI_TRACK_FAILED);
        CaseName(AI_TRACK_PARAM_INVALID);
        CaseName(AI_FORWARD_FAILED);
        CaseName(AI_PARSE_OUTPUT_FAILED);
        CaseName(OperationNotSupport);
        CaseName(ExistedPersonSerialNumber);
        CaseName(PolygonIntersection);
        CaseName(VcpCheckFailed);
        CaseName(AuthApiCallFailed);
        CaseName(AuthSignVerifyFailed);
        CaseName(AuthQueryFailed);
        CaseName(AuthAlgorithmFailed);
        CaseName(AuthServiceFailed);
        CaseName(AuthPlatFailed);
        CaseName(AuthEmpty);
        CaseName(ActionAlgNotExist);
        CaseName(ActionAlgDownLoadFailed);
        CaseName(ActionAlgGetAtomicCodeList);
        CaseName(ActionAlgCreateFailed);
        CaseName(ActionAlgLoadFailed);
        CaseName(ActionFailed);
        CaseName(ActionAlgArrangeConfigFail);
        default:
            return {};
    }
}
#undef CaseName

}  // namespace anet::vision::util
