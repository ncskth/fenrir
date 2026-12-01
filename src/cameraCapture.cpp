#include <cameraCapture.h>

namespace FenrirEyes {

    using namespace std::chrono_literals;
    using namespace std;


    void cameraCapture(
        const string serial,
        queue<dv::EventStore>& outgoingEvents
        ) {

        // Open the stereo camera with camera names from calibration
        auto camera  = dv::io::camera::open(serial);

        // Make sure both cameras support event stream output, throw an error otherwise
        if (!camera->isEventStreamAvailable()) {
            throw dv::exceptions::RuntimeError("Input camera does not provide an event stream.");
        }

        while (camera->isRunning()) {
            if (const auto raw = camera->getNextEventBatch()) {
                outgoingEvents.push(*raw);
            } else {
                this_thread::sleep_for(1ms);
            }
        }
    }

    /*
    void leftCameraCapture(
        const cv::Size resolution,
        const string serial,
        const string hotPixelXFile,
        const string hotPixelYFile,
        const int highPassMicroseconds,
        const int accumulatorTimeConstant,
        const double accumulatorGain,
        const int sendIntervalMilliseconds,
        const int maxEventsInBuffer,
        const cv::Mat undistortRectifyMat1,
        const cv::Mat undistortRectifyMat2,
        queue<vector<tuple<int, int>>>& outgoingEvents,
        cv::Mat& image,
        vector<int64_t>& timestamps,
        queue<vector<dv::IMU>>& outgoingIMU
        ) {

        // Open the stereo camera with camera names from calibration
        auto camera  = dv::io::camera::open(serial);

        // Make sure both cameras support event stream output, throw an error otherwise
        if (!camera->isEventStreamAvailable()) {
            throw dv::exceptions::RuntimeError("Input camera does not provide an event stream.");
        }
        if (!camera->isImuStreamAvailable()) {
            throw dv::exceptions::RuntimeError("Input camera does not provide an IMU stream.");
        }

        dv::noise::BackgroundActivityNoiseFilter highPass(resolution, highPassMicroseconds*1us);
        //dv::noise::LowPassFilter lowPass(resolution, lowPassHz);

        auto hotPixelsX = cnpy::npy_load(hotPixelXFile);
        auto hotPixelsY = cnpy::npy_load(hotPixelYFile);
        cv::Mat mask(resolution, CV_8UC1, cv::Scalar(255));
        for(size_t i = 0; i < hotPixelsX.num_vals; i++) {
            int x = hotPixelsX.data<int>()[i];
            int y = hotPixelsY.data<int>()[i];
            mask.at<uchar>(x, y) = 0;
        }
        dv::EventMaskFilter maskFilter(mask);

        vector<tuple<int, int>> eventBuffer(maxEventsInBuffer);
        int bufferIndex = 0;
        vector<dv::IMU> imuBuffer;

        // Initialize an accumulator with some resolution
        dv::Accumulator accumulator(resolution);

        // Apply configuration, these values can be modified to taste
        //accumulator.setMinPotential(0.f);
        //accumulator.setMaxPotential(1.f);
        //accumulator.setNeutralPotential(0.5f);
        //accumulator.setEventContribution(accumulatorGain);
        //accumulator.setDecayFunction(dv::Accumulator::Decay::EXPONENTIAL);
        //accumulator.setDecayParam(1e3*accumulatorTimeConstant);
        //accumulator.setIgnorePolarity(false);
        //accumulator.setSynchronousDecay(false);

        auto inverted = buildScatterIndex(undistortRectifyMat1, undistortRectifyMat2, resolution.height, resolution.width);
        cv::Mat redistortRectifyMat1 = get<0>(inverted);
        cv::Mat redistortRectifyMat2 = get<1>(inverted);

        cout << "Left camera ready!" << endl;
        sync_point.arrive_and_wait();

        auto lastQPush = chrono::high_resolution_clock::now();

        while (camera->isRunning()) {
            if (const auto raw = camera->getNextEventBatch()) {
                //highPass.accept(*raw);
                //const auto high = highPass.generateEvents();
                //lowPass.accept(high);
                //const auto low = lowPass.generateEvents();
                //maskFilter.accept(*raw);
                //const auto masked = maskFilter.generateEvents();
                auto future = async(launch::async, [&] {
                    return updateImageAndTimestampsReturnEvents(
                        accumulatorTimeConstant,
                        accumulatorGain,
                        resolution.width,
                        ref(redistortRectifyMat1),
                        ref(redistortRectifyMat2),
                        *raw,
                        0,
                        (int)(raw->size())/2,
                        image,
                        timestamps);
                });

                auto firstRectifiedEvents = updateImageAndTimestampsReturnEvents(
                    accumulatorTimeConstant,
                    accumulatorGain,
                    resolution.width,
                    ref(redistortRectifyMat1),
                    ref(redistortRectifyMat2),
                    *raw,
                    (int)(raw->size())/2,
                    (int)(raw->size()),
                    image,
                    timestamps);

                auto lastRectifiedEvents = future.get();

                for(auto ev : firstRectifiedEvents) {
                    eventBuffer[bufferIndex] = ev;
                    bufferIndex++;
                    bufferIndex %= maxEventsInBuffer;
                }
                for(auto ev : firstRectifiedEvents) {
                    eventBuffer[bufferIndex] = ev;
                    bufferIndex++;
                    bufferIndex %= maxEventsInBuffer;
                }
            }

            if (const auto imuBatch = camera->getNextImuBatch()) {
                imuBuffer.insert(imuBuffer.end(), imuBatch->begin(), imuBatch->end());
            }

            auto now = chrono::high_resolution_clock::now();
            if (now - lastQPush > sendIntervalMilliseconds * 1ms && imuBuffer.size() > 1 && eventBuffer.size() > 1) {
                outgoingEvents.push(eventBuffer);
                //eventBuffer = dv::EventStore();
                bufferIndex = 0;

                //dv::Frame frame = accumulator.generateFrame();
                //cv::Mat imageDistorted = frame.image;
                //cv::Mat image;
                ////cv::undistort(imageDistorted, image, cameraMatrix, distortionCoeffs);
                //cv::remap(imageDistorted, image, undistortRectifyMat1, undistortRectifyMat2, cv::INTER_LINEAR);
                //cv::Mat blurred;
                //cv::blur(image, blurred, cv::Size(3, 3));
                //outgoingImages1.push(blurred);
                //cv::Mat frameToDepth;
                //blurred.convertTo(frameToDepth, CV_64F);
                //outgoingImages2.push(frameToDepth);
                //outgoingIMU.push(imuBuffer);
                //imuBuffer.clear();

                sync_point.arrive_and_wait();
                lastQPush = now;
            }
        }
    }
    */
}