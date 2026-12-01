#include <dv-processing/io/camera/discovery.hpp>
#include <dv-processing/visualization/event_visualizer.hpp>
#include <dv-processing/data/generate.hpp>
#include <dv-processing/noise/background_activity_noise_filter.hpp>
#include <dv-processing/noise/frequency_filters.hpp>
#include <dv-processing/core/core.hpp>
#include <dv-processing/camera/calibration_set.hpp>

#include <opencv2/opencv.hpp>

#include <queue>
#include <iostream>
#include <string>
#include <barrier>
#include <future>

#include <cnpy.h>

namespace FenrirEyes {
    using namespace std;

    void cameraCapture(
        const string serial,
        queue<dv::EventStore>& outgoingEvents
    );
}