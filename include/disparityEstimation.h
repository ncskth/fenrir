#pragma once

#include <opencv2/opencv.hpp>
#include <dv-processing/core/core.hpp>

#include <queue>
#include <iostream>
#include <future>

namespace FenrirEyes {
    using namespace std;

    struct StereoBlockMatch {
        int32_t x;
        int32_t y;
        int32_t pixelDisparity;
    };

    void depthEstimationLoop(
        const int numThreads,
        const double minVariance,
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        queue<vector<tuple<int, int>>>& incomingLeftEvents,
        Eigen::MatrixXd& leftImage,
        Eigen::MatrixXd& rightImage,
        queue<vector<StereoBlockMatch>>& outgoingEstimates
    );
}