// FaceDto — Value-type DTOs for FaceLib, Person, and FacePic entities.

#include "service/face/dto/FaceDto.h"

#include "flow/face/FaceLib.h"
#include "flow/face/FacePic.h"
#include "flow/face/Person.h"

namespace anet::vision::service {

FaceLibView FaceLibView::From(const anet::vision::FaceLibPtr& lib) {
    return {lib->GetId(),          lib->GetName(),       lib->GetFaceCount(), lib->GetFaceMaxCount(),
            lib->GetPersonCount(), lib->GetCreateTime(), lib->GetData()};
}

FacePicView FacePicView::From(const anet::vision::FacePicPtr& pic) {
    return {pic->GetId(), pic->GetFeature()};
}

PersonView PersonView::From(const anet::vision::PersonPtr& p) {
    return {p->GetId(),         p->GetName(),       p->GetSerialNumber(),
            p->GetCreateTime(), p->GetUpdateTime(), p->GetPictureCount()};
}

PersonDetailView PersonDetailView::From(const anet::vision::PersonPtr& p) {
    PersonDetailView detail;
    detail.basic      = PersonView::From(p);
    detail.faceLibIds = p->GetFaceLibId();
    for (auto&& pic : p->GetPictures()) {
        detail.pictures.push_back(FacePicView::From(pic));
    }
    for (auto&& lib : p->GetFaceLibs()) {
        detail.faceLibs.push_back(FaceLibView::From(lib));
    }
    return detail;
}

}  // namespace anet::vision::service
