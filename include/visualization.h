#include <disparityEstimation.h>

namespace FenrirEyes {
    using namespace std;

    cv::Mat drawDepthFrame(
        const vector<StereoBlockMatch>& disparityMeasurements,
        int searchStart,
        int searchStop
    );

    cv::Mat drawDepthColorKey(
        double focalLength,
        double baseline,
        int sbmSearchStart,
        int sbmSearchStop
    );

    void updateDepthDemoFrame(
        int sbmSearchStart,
        int sbmSearchStop,
        vector<StereoBlockMatch>& depthResults,
        cv::Mat& leftImage,
        cv::Mat& rightImage,
        cv::Mat& image
    );
}