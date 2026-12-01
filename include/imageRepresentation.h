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

namespace Fenrir {
    using namespace std;

    void asyncLowPassImageRepresentation(
        const cv::Size resolution,
        //const string serial,
        //const string hotPixelXFile,
        //const string hotPixelYFile,
        //const int highPassMicroseconds,
        const int accumulatorTimeConstant,
        const double accumulatorGain,
        //const int sendIntervalMilliseconds,
        const cv::Mat undistortRectifyMat1,
        const cv::Mat undistortRectifyMat2,
        queue<dv::EventStore>& incomingEvents,
        Eigen::MatrixXd& image,
        vector<int64_t>& timestamps
    );

    void asyncLowPassImageRepresentationReturnEvents(
        const cv::Size resolution,
        //const string serial,
        const string hotPixelXFile,
        const string hotPixelYFile,
        //const int highPassMicroseconds,
        const int accumulatorTimeConstant,
        const double accumulatorGain,
        const int sendIntervalMilliseconds,
        const int maxEventsInBuffer,
        const cv::Mat undistortRectifyMat1,
        const cv::Mat undistortRectifyMat2,
        queue<dv::EventStore>& incomingEvents,
        queue<vector<tuple<int, int>>>& outgoingEvents,
        Eigen::MatrixXd& image,
        vector<int64_t>& timestamps
        //queue<vector<dv::IMU>>& outgoingIMU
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