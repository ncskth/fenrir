#include <dv-processing/io/camera/discovery.hpp>
#include <dv-processing/core/core.hpp>
#include <dv-processing/camera/calibration_set.hpp>

#include <boost/program_options.hpp>
#include <zmq.hpp>

#include <visualization.h>
#include <receiver.hpp>
#include <calibData.h>

using namespace std;
using namespace FenrirEyes;

int depthDemoMain(
    string calibJSONPath,
    string videoName,
    bool recordVideo,
    int fps,
    int sbmSearchStart,
    int sbmSearchStop
) {

    if (calibJSONPath.empty()) {
        cerr << "error: --calibration-json is required for depth estimation demo\n";
        return 1;
    }

    CalibData calibData = loadCalibData(calibJSONPath);

    Receiver receiver = Receiver("tcp://*:5555");

    cv::namedWindow("Depth Demo", cv::WINDOW_NORMAL);

    // use rectified camera matrix to compute disparity-to-depth conversion rate
    cv::Mat depthColorKey = drawDepthColorKey(
        calibData.focalLength,
        calibData.baseline,
        sbmSearchStart,
        sbmSearchStop
    );
    cv::Mat image = cv::Mat::zeros(960, 1280, CV_8UC3);
    // Place the color key at [0:480, 640:840].
    depthColorKey.copyTo(image(cv::Rect(640, 0, depthColorKey.cols, depthColorKey.rows)));

    vector<cv::Mat> videoFrames;

    atomic<bool> enterPressed{false};
    thread enterThread([&enterPressed]() {
        std::string line;
        std::getline(std::cin, line);
        enterPressed = true;
    });
    enterThread.detach();

    while (!enterPressed) {
        RecvResult r = receiver.receiveFullDepthFrame();
        updateDepthDemoFrame(
            sbmSearchStart,
            sbmSearchStop,
            r.disparityEvents,
            r.leftImage,
            r.rightImage,
            ref(image)
        );

        if (recordVideo) {
            videoFrames.push_back(image.clone());
        }

        cv::imshow("Depth Demo", image);
        cv::waitKey(2);

    }

    if (recordVideo && !videoFrames.empty()) {
        cout << "Saving video . . ." << endl;
        int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        cv::VideoWriter writer(videoName, fourcc, fps,
                            cv::Size(1280, 960));
        if (!writer.isOpened()) {
            writer.open(videoName,
                        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                        fps, cv::Size(1280, 960));
        }
        if (!writer.isOpened()) {
            throw runtime_error("no usable VideoWriter backend");
        }
        for (const auto& f : videoFrames) {
            writer.write(f);
        }
        writer.release();
    }

    cv::destroyAllWindows();
    receiver.shutdown();

    return 0;
}

int basicViewerMain(
    string videoName,
    bool recordVideo,
    int fps
) {

    Receiver receiver = Receiver("tcp://*:5555");

    cv::namedWindow("Event Viewer", cv::WINDOW_NORMAL);

    vector<cv::Mat> videoFrames;

    atomic<bool> enterPressed{false};
    thread enterThread([&enterPressed]() {
        std::string line;
        std::getline(std::cin, line);
        enterPressed = true;
    });
    enterThread.detach();

    while (!enterPressed) {
        cv::Mat img = receiver.receiveFullViewerFrame();

        if (recordVideo) {
            videoFrames.push_back(img);
        }

        cv::imshow("Event Viewer", img);
        cv::waitKey(2);

    }

    if (recordVideo && !videoFrames.empty()) {
        cout << "Saving video . . ." << endl;
        int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        cv::VideoWriter writer(videoName, fourcc, fps,
                            cv::Size(1280, 480));
        if (!writer.isOpened()) {
            writer.open(videoName,
                        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                        fps, cv::Size(1280, 480));
        }
        if (!writer.isOpened()) {
            throw runtime_error("no usable VideoWriter backend");
        }
        for (const auto& f : videoFrames) {
            writer.write(f);
        }
        writer.release();
    }

    cv::destroyAllWindows();
    receiver.shutdown();

    return 0;
}

int main(int argc, char* argv[]) {

    namespace po = boost::program_options;

    string mode;
    string calibJSONPath;
    string videoName;
    int fps;
    int sbmSearchStart;
    int sbmSearchStop;

    po::options_description desc("Allowed options");
    desc.add_options()
        ("mode", po::value<string>(&mode)->default_value("depth"), "What kind of demo to render. This governs what kind of packets the TCP socket expects")
        ("calibration-json", po::value<string>(&calibJSONPath)->default_value(""), "Camera calibration file written in JSON according to inivation standards")
        ("video-filename", po::value<string>(&videoName)->default_value(""), "Filename for video recording. Don't record video if not provided")
        ("fps", po::value<int>(&fps)->default_value(10), "Default frame rate of recorded video")
        ("sbm-search-start", po::value<int>(&sbmSearchStart)->default_value(0), "Matching a block from the left camera will check at most this many blocks from the right camera.")
        ("sbm-search-stop", po::value<int>(&sbmSearchStop)->default_value(100), "Matching a block from the left camera will check at most this many blocks from the right camera.");

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);

    bool recordVideo = !videoName.empty();

    if (recordVideo) {
        cout << "Recording video. Press ENTER to save video and quit" << endl;
    } else {
        cout << "Not recording video. Press ENTER to quit." << endl;
    }

    if (mode == "depth") {
        return depthDemoMain(
            calibJSONPath,
            videoName,
            recordVideo,
            fps,
            sbmSearchStart,
            sbmSearchStop
        );
    } else if (mode == "basic") {
        return basicViewerMain(
            videoName,
            recordVideo,
            fps
        );
    } else {
        cout << "Mode " << mode << " not recognized!" << endl;
        return 1;
    }
}
