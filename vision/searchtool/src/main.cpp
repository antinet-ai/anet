#include "MainWindow.h"

#include <QApplication>

int main(int argc, char* argv[]) {
    QApplication app(argc, argv);
    QApplication::setApplicationName("VisionboxSearchTool");
    QApplication::setOrganizationName("vision");

    MainWindow window;
    window.show();

    return QApplication::exec();
}
