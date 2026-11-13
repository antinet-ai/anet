#pragma once

namespace anet::vision::app {

void SwDevicePreInit();
void SwDeviceInit();
void SwDeviceRun();  // Blocking — runs the HTTP server event loop.
void SwDeviceDestroy();

}  // namespace anet::vision::app
