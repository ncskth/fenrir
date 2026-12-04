#pragma once

#include <opencv2/opencv.hpp>
#include <dv-processing/core/core.hpp>

#include <queue>
#include <iostream>
#include <future>

namespace FenrirEyes {
    using namespace std;

    struct StereoBlockMatch {
        int64_t x;
        int64_t y;
        int64_t pixelDisparity;
    };

    void depthEstimationLoop(
        const int64_t numThreads,
        // minimum variance scaled by 255*255
        const int64_t minVariance,
        // minimum correlation in (-1, 1)
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        const Eigen::MatrixX<int8_t>& leftImage,
        const Eigen::MatrixX<int8_t>& rightImage,
        queue<vector<tuple<int64_t, int64_t>>>& incomingLeftEvents,
        queue<vector<StereoBlockMatch>> &outgoingEstimates
    );
}