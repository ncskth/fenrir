#include <dv-processing/io/camera/discovery.hpp>
#include <dv-processing/core/core.hpp>
#include <dv-processing/camera/calibration_set.hpp>

#include <opencv2/viz.hpp>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>

#include <boost/program_options.hpp>

#include <Eigen/Dense>

#include <cnpy.h>

#include <iostream>
#include <string>

#include <cameraCapture.h>
#include <imageRepresentation.h>
#include <tracking.h>
#include <disparityEstimation.h>
#include <sender.hpp>
#include <visualization.h>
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
    int readCameraMilliseconds;
    int64_t eventAccumulatorMilliseconds;
    int8_t eventAccumulatorGain;
    double minBlockVariance;
    double minBlockCorrelation;
    int maxEventsInBuffer;
    int sbmEventDownsampling;
    int sbmHalfBlockWidth;
    int sbmHalfBlockHeight;
    int sbmNumThreads;
    int sbmSearchStart;
    int sbmSearchStop;

    po::options_description desc("Allowed options");
    desc.add_options()
        ("calibration-json", po::value<std::string>(&calibJSONPath), "Camera calibration file written in JSON according to inivation standards")
        ("hot-pixels-dir", po::value<std::string>(&hotPixelsDir), "In which directory to find numpy files describing which camera pixels are hot")
        ("client-addr", po::value<std::string>(&clientAddr), "Address of of the visualization client to create a TCP connection with")
        ("read-camera-ms", po::value<int>(&readCameraMilliseconds)->default_value(50), "Interval in milliseconds in which buffered data from the camera is sent to the rest of the system")
        ("event-accumulator-ms", po::value<int64_t>(&eventAccumulatorMilliseconds)->default_value(5000), "Decay constant of the event accumulator in milliseconds")
        ("event-accumulator-gain", po::value<int8_t>(&eventAccumulatorGain)->default_value(61), "Contribution of individual events to the accumulator")
        ("sbm-min-variance", po::value<double>(&minBlockVariance)->default_value(0.05), "Minimum variance that a time surface patch must possess to be matched.")
        ("sbm-event-downsampling", po::value<int>(&sbmEventDownsampling)->default_value(1), "Rate at which we downsample events to get blocks for SBM")
        ("sbm-min-correlation", po::value<double>(&minBlockCorrelation)->default_value(.7), "Minimum correlation between two matched blocks in stereo block matching.")
        ("max-events-in-buffer", po::value<int>(&maxEventsInBuffer)->default_value(4800), "Maximum number of events which the left camera sends into the system at a time")
        ("sbm-half-block-width", po::value<int>(&sbmHalfBlockWidth)->default_value(20), "Block width used in SBM minus 1 divided by two.")
        ("sbm-half-block-height", po::value<int>(&sbmHalfBlockHeight)->default_value(10), "Block height used in SBM minus 1 divided by two.")
        ("sbm-num-threads", po::value<int>(&sbmNumThreads)->default_value(1), "Number of threads used for SBM.")
        ("sbm-search-start", po::value<int>(&sbmSearchStart)->default_value(10), "Block matching will start at this pixel disparity")
        ("sbm-search-stop", po::value<int>(&sbmSearchStop)->default_value(250), "Block matching will end at this pixel disparity");

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);

    cout << "Camera calibration file: " << calibJSONPath << endl;
    cout << "Hot pixel directory: " << hotPixelsDir << endl;
    cout << "Interval at which camera data is collected: " << readCameraMilliseconds << "ms" << endl;
    cout << "Event accumulator decay time constant: " << eventAccumulatorMilliseconds << "ms" << endl;
    cout << "Event accumulator gain per event: " << eventAccumulatorGain << endl;
    cout << "SBM minimum block variance: " << minBlockVariance << endl;
    cout << "SBM minimum block correlation: " << minBlockCorrelation << endl;
    cout << "Maximum number of events in buffer: " << maxEventsInBuffer << endl;
    cout << "SBM downsampling rate of events to obtain block centers: " << sbmEventDownsampling << endl;
    cout << "SBM half block width: " << sbmHalfBlockWidth << endl;
    cout << "SBM half block height: " << sbmHalfBlockHeight << endl;
    cout << "SBM number of threads: " << sbmNumThreads << endl;
    cout << "SBM search start: " << sbmSearchStart << endl;
    cout << "SBM search stop: " << sbmSearchStop << endl;

    CalibData calibData = loadCalibData(calibJSONPath);

    /*
    auto imuCalib = calibration.getImuCalibration("S0").value();
    cv::Point3f gyroBias = imuCalib.omegaOffsetAvg;
    cv::Point3f accelBias = imuCalib.accOffsetAvg;
    */

    //queue<dv::EventStore> leftEventsToImage;
    //queue<dv::EventStore> rightEventsToImage;
    queue<vector<tuple<int64_t, int64_t>>> leftEventsToDepth;
    //queue<vector<dv::IMU>> imuQueue;
    //queue<cv::Mat> velocityVisQueue;
    queue<vector<StereoBlockMatch>> depthEstimateQueue;

    Eigen::MatrixX<int8_t> leftImage = Eigen::MatrixX<int8_t>::Zero(calibData.height, calibData.width);
    Eigen::MatrixX<int8_t> rightImage = Eigen::MatrixX<int8_t>::Zero(calibData.height, calibData.width);
    vector<int64_t> leftTimestamps(calibData.resolution.area());
    vector<int64_t> rightTimestamps(calibData.resolution.area());
    for(int i = 0; i < calibData.resolution.area(); i++) {
        leftTimestamps[i] = 0;
        rightTimestamps[i] = 0;
    }

    //cv::Mat trajectoryVisualization = cv::Mat::zeros(400, 400, CV_8UC1);

    /*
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
    */
    thread leftImageRepresentationThread(
        &asyncLowPassImageRepresentationReturnEvents,
        calibData.leftCameraName,
        calibData.resolution,
        hotPixelsDir + "/hot_pixels_left_x.npy",
        hotPixelsDir + "/hot_pixels_left_y.npy",
        sbmEventDownsampling,
        1e3*eventAccumulatorMilliseconds,
        eventAccumulatorGain,
        readCameraMilliseconds,
        maxEventsInBuffer,
        calibData.leftUndistortRectifyMap1,
        calibData.leftUndistortRectifyMap2,
        //ref(leftEventsToImage),
        ref(leftEventsToDepth),
        ref(leftImage),
        ref(leftTimestamps)
    );
    thread rightImageRepresentationThread(
        &asyncLowPassImageRepresentation,
        calibData.rightCameraName,
        calibData.resolution,
        1e3*eventAccumulatorMilliseconds,
        eventAccumulatorGain,
        calibData.rightUndistortRectifyMap1,
        calibData.rightUndistortRectifyMap2,
        //ref(rightEventsToImage),
        ref(rightImage),
        ref(rightTimestamps)
    );

    //thread trackingThread(
    //    &imuPreintegration,
    //    gyroBias,
    //    accelBias,
    //    ref(imuQueue),
    //    ref(velocityVisQueue)
    //);

    thread depthEstimationThread(
        &depthEstimationLoop,
        sbmNumThreads,
        (int64_t)(255*255*minBlockVariance),
        minBlockCorrelation,
        sbmHalfBlockWidth,
        sbmHalfBlockHeight,
        sbmSearchStart,
        sbmSearchStop,
        ref(leftImage),
        ref(rightImage),
        ref(leftEventsToDepth),
        ref(depthEstimateQueue)
    );

    if(clientAddr.empty()) {

        cv::namedWindow("Depth Demo", cv::WINDOW_NORMAL);

        cv::Mat depthColorKey = drawDepthColorKey(
            calibData.focalLength,
            calibData.baseline,
            sbmSearchStart,
            sbmSearchStop
        );
        cv::Mat image = cv::Mat::zeros(960, 1280, CV_8UC3);
        // Place the color key at [0:480, 640:840].
        depthColorKey.copyTo(image(cv::Rect(640, 0, depthColorKey.cols, depthColorKey.rows)));

        while (true) {

            if (!depthEstimateQueue.empty()) {
                auto depthResults = depthEstimateQueue.front();
                depthEstimateQueue.pop();

                // convert to opencv
                Eigen::MatrixX<uint8_t> leftImageU8, rightImageU8;
                leftImageU8  = (leftImage.array() + (uint8_t)128).cast<uint8_t>();
                rightImageU8 = (rightImage.array() + (uint8_t)128).cast<uint8_t>();
                cv::Mat leftImageToRender, rightImageToRender;
                cv::eigen2cv(leftImageU8, leftImageToRender);
                cv::eigen2cv(rightImageU8, rightImageToRender);

                //convert to u8
                //leftImageToRender = 255*leftImageToRender;
                //rightImageToRender = 255*rightImageToRender;
                //cv::Mat leftImageU8, rightImageU8;
                //leftImageToRender.convertTo(leftImageU8, CV_8UC1);
                //rightImageToRender.convertTo(rightImageU8, CV_8UC1);

                updateDepthDemoFrame(
                    sbmSearchStart,
                    sbmSearchStop,
                    depthResults,
                    leftImageToRender,
                    rightImageToRender,
                    ref(image)
                );

                // write to display
                cv::imshow("Depth Demo", image);
                cv::waitKey(2);
            } else {
                // Wait for a small amount of time to avoid CPU overhaul
                this_thread::sleep_for(chrono::milliseconds(2));
            }

            /*
            if (!imuQueue.empty()) {
                imuQueue.pop();
            }
            */

        }
    }
    else {
        auto sender = Sender("tcp://" + clientAddr + ":5555");

        while (true) {
            if (!depthEstimateQueue.empty()) {
                auto depthResults = depthEstimateQueue.front();
                depthEstimateQueue.pop();

                // convert to opencv
                Eigen::MatrixX<uint8_t> leftImageU8, rightImageU8;
                leftImageU8  = (leftImage.array() + (uint8_t)128).cast<uint8_t>();
                rightImageU8 = (rightImage.array() + (uint8_t)128).cast<uint8_t>();
                cv::Mat leftImageToRender, rightImageToRender;
                cv::eigen2cv(leftImageU8, leftImageToRender);
                cv::eigen2cv(rightImageU8, rightImageToRender);

                //convert to u8
                //leftImageToRender = 255*leftImageToRender;
                //rightImageToRender = 255*rightImageToRender;
                //cv::Mat leftImageU8, rightImageU8;
                //leftImageToRender.convertTo(leftImageU8, CV_8UC1);
                //rightImageToRender.convertTo(rightImageU8, CV_8UC1);

                sender.sendFullDepthFrame(leftImageToRender, rightImageToRender, depthResults);
            } else {
                // Wait for a small amount of time to avoid CPU overhaul
                this_thread::sleep_for(chrono::milliseconds(2));
            }
            /*
            if (!imuQueue.empty()) {
                imuQueue.pop();
            }
            */
        }
    }
    return 0;
}