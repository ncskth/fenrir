#include <dv-processing/io/camera/discovery.hpp>
#include <dv-processing/core/core.hpp>
#include <dv-processing/camera/calibration_set.hpp>

#include <opencv2/viz.hpp>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>

#include <boost/program_options.hpp>

#include <cnpy.h>

#include <iostream>
#include <condition_variable>
#include <future>
#include <string>

#include <cameraCapture.h>
#include <imageRepresentation.h>
#include <disparityEstimation.h>
#include <sender.hpp>
#include <calibData.h>

using namespace FenrirEyes;

using namespace std::chrono_literals;
using namespace std;

int main(int argc, char* argv[])
{

    namespace po = boost::program_options;

    string calibJSONPath;
    string hotPixelsDir;
    string clientAddr;
    int highPassMicroseconds;
    double lowPassHz;
    int renderImageMilliseconds;

    po::options_description desc("Allowed options");
    desc.add_options()
        ("calibration-json", po::value<std::string>(&calibJSONPath), "Camera calibration file written in JSON according to inivation standards")
        ("hot-pixels-dir", po::value<std::string>(&hotPixelsDir), "In which directory to find numpy files describing which camera pixels are hot")
        ("client-addr", po::value<std::string>(&clientAddr)->default_value(""), "If empty, visualize on the local machine, otherwise, send visualization frames to this IP address")
        ("high-pass-us", po::value<int>(&highPassMicroseconds)->default_value(-1), "Background noise filter time constant in microseconds (-1 for no filter)")
        ("low-pass-hz", po::value<double>(&lowPassHz)->default_value(-1.0), "Low pass filter frequency (inverse of refractory period, -1 for no filter)")
        ("render-image-ms", po::value<int>(&renderImageMilliseconds)->default_value(20), "Interval in milliseconds in which buffered data from the camera is sent to the rest of the system");

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);

    cout << "Camera calibration file: " << calibJSONPath << endl;
    if (hotPixelsDir.size() > 0) {
        cout << "Hot pixel directory: " << hotPixelsDir << endl;
    } else {
        cout << "Not using hot pixel filter." << endl;
    }
    if (highPassMicroseconds > 0) {
        cout << "Background activity filter time constant: " << highPassMicroseconds << "us" << endl;
    } else {
        cout << "Not using background activity filter" << endl;
    }
    if (lowPassHz > 0.0) {
        cout << "Low pass frequency on events: " << lowPassHz << "Hz" << endl;
    } else {
        cout << "Not using low-pass (refractory) filter." << endl;
    }
    cout << "Interval at which event frames are generated: " << renderImageMilliseconds << "ms" << endl;

    string hotPixelsXFileLeft = "",
           hotPixelsXFileRight = "",
           hotPixelsYFileLeft = "",
           hotPixelsYFileRight = "";
    if (hotPixelsDir.size() > 0) {
        hotPixelsXFileLeft = hotPixelsDir + "/hot_pixels_left_x.npy";
        hotPixelsYFileLeft = hotPixelsDir + "/hot_pixels_left_y.npy";
        hotPixelsXFileRight = hotPixelsDir + "/hot_pixels_right_x.npy";
        hotPixelsYFileRight = hotPixelsDir + "/hot_pixels_right_y.npy";
    }

    CalibData calibData = loadCalibData(calibJSONPath);

    queue<dv::EventStore> leftEventsToImage;
    queue<dv::EventStore> rightEventsToImage;

    queue<cv::Mat> leftImageQueue;
    queue<cv::Mat> rightImageQueue;

    thread leftCameraCaptureThread(
        &cameraCapture,
        calibData.leftCameraName,
        ref(leftEventsToImage)
    );
    thread rightCameraCaptureThread(
        &cameraCapture,
        calibData.rightCameraName,
        ref(rightEventsToImage)
    );
    thread leftImageRepresentationThread(
        &basicImageRepresentation,
        calibData.resolution,
        hotPixelsXFileLeft,
        hotPixelsYFileLeft,
        highPassMicroseconds,
        lowPassHz,
        renderImageMilliseconds,
        calibData.leftUndistortRectifyMap1,
        calibData.leftUndistortRectifyMap2,
        ref(leftEventsToImage),
        ref(leftImageQueue)
    );
    thread rightImageRepresentationThread(
        &basicImageRepresentation,
        calibData.resolution,
        hotPixelsXFileRight,
        hotPixelsYFileRight,
        highPassMicroseconds,
        lowPassHz,
        renderImageMilliseconds,
        calibData.rightUndistortRectifyMap1,
        calibData.rightUndistortRectifyMap2,
        ref(rightEventsToImage),
        ref(rightImageQueue)
    );

    if(clientAddr.empty()) {

        cv::namedWindow("Event Viewer", cv::WINDOW_NORMAL);

        cv::Mat image = cv::Mat::zeros(480, 1280, CV_8UC3);

        while (true) {

            if (!leftImageQueue.empty() && !rightImageQueue.empty()) {
                cv::Mat leftImage = leftImageQueue.front();
                cv::Mat rightImage = rightImageQueue.front();
                leftImageQueue.pop();
                rightImageQueue.pop();

                cv::hconcat(leftImage, rightImage, image);

                // write to display
                cv::imshow("Event Viewer", image);
                cv::waitKey(2);
            } else {
                // Wait for a small amount of time to avoid CPU overhaul
                this_thread::sleep_for(chrono::milliseconds(1));
            }
        }
    }
    /*
    else {
        auto sender = Sender("tcp://" + clientAddr + ":5555");

        while (true) {
            if (!depthEstimateQueue.empty()) {
                auto depthResults = depthEstimateQueue.front();
                depthEstimateQueue.pop();

                cv::Mat leftImageToRender = 255*leftImage;
                cv::Mat rightImageToRender = 255*rightImage;
                cv::Mat leftImageU8, rightImageU8;
                leftImageToRender.convertTo(leftImageU8, CV_8UC1);
                rightImageToRender.convertTo(rightImageU8, CV_8UC1);

                sender.sendFullDepthFrame(leftImageU8, rightImageU8, depthResults);
            }

            // Wait for a small amount of time to avoid CPU overhaul
            this_thread::sleep_for(chrono::milliseconds(2));
        }
    }
    */
    return 0;
}