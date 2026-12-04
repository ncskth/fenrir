#include <dv-processing/io/camera/discovery.hpp>
#include <dv-processing/visualization/event_visualizer.hpp>
#include <dv-processing/data/generate.hpp>
#include <dv-processing/noise/background_activity_noise_filter.hpp>
#include <dv-processing/noise/frequency_filters.hpp>
#include <dv-processing/core/core.hpp>
#include <dv-processing/camera/calibration_set.hpp>

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

#include <queue>
#include <cmath>
#include <iostream>
#include <string>
#include <barrier>
#include <future>

#include <cnpy.h>

namespace FenrirEyes {
    using namespace std;

    void asyncLowPassImageRepresentation(
        const string serial,
        const cv::Size resolution,
        const int64_t decay,
        const int8_t gain,
        const cv::Mat undistortRectifyMat1,
        const cv::Mat undistortRectifyMat2,
        queue<dv::EventStore>& incomingEvents,
        Eigen::MatrixX<int8_t>& image,
        vector<int64_t>& timestamps
    );

    void asyncLowPassImageRepresentationReturnEvents(
        const string serial,
        const cv::Size resolution,
        const string hotPixelXFile,
        const string hotPixelYFile,
        const int eventDownsampling,
        const int decay,
        const double gain,
        const int sendIntervalMilliseconds,
        const int maxEventsInBuffer,
        const cv::Mat undistortRectifyMat1,
        const cv::Mat undistortRectifyMat2,
        queue<vector<tuple<int, int>>>& outgoingEvents,
        Eigen::MatrixX<int8_t>& image,
        vector<int64_t>& timestamps
    );

    void basicImageRepresentation(
        const cv::Size resolution,
        const string hotPixelXFile,
        const string hotPixelYFile,
        const int highPassMicroseconds,
        const double lowPassHz,
        const int readCameraMilliseconds,
        const cv::Mat undistortRectifyMat1,
        const cv::Mat undistortRectifyMat2,
        queue<dv::EventStore>& incomingEvents,
        queue<cv::Mat>& outgoingImages
    );
}