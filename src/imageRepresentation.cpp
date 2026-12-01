#include <imageRepresentation.h>

namespace Fenrir {

    using namespace chrono_literals;
    using namespace std;

    barrier sync_point(2);

    tuple<Eigen::MatrixXi, Eigen::MatrixXi> buildScatterIndex(
        const Eigen::MatrixXf& undistortRectifyMap1,
        const Eigen::MatrixXf& undistortRectifyMap2,
        const int height, const int width
    ) {
        Eigen::MatrixXi mapX = Eigen::MatrixXi::Zero(height, width);
        Eigen::MatrixXi mapY = Eigen::MatrixXi::Zero(height, width);
        Eigen::MatrixXf scoreX = Eigen::MatrixXf::Ones(height, width);
        Eigen::MatrixXf scoreY = Eigen::MatrixXf::Ones(height, width);

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                float xf = undistortRectifyMap1(y, x);
                float yf = undistortRectifyMap2(y, x);

                long xl = lround(xf);
                long yl = lround(yf);

                float errx = abs(xf - xl);
                float erry = abs(yf - yl);

                // first check if the nearest integer pixel is the best fit
                if (errx < scoreX(yl, xl) && erry < scoreY(yl, xl)) {
                    mapX(yl, xl) = x;
                    mapY(yl, xl) = y;
                    scoreX(yl, xl) = errx;
                    scoreY(yl, xl) = erry;
                }
                // otherwise check all four neighbors
                else {
                    xl = floorl(xf);
                    yl = floorl(yf);
                    errx = abs(xf - xl);
                    erry = abs(yf - yl);
                    if (errx < scoreX(yl, xl) && erry < scoreY(yl, xl)) {
                        mapX(yl, xl) = x;
                        mapY(yl, xl) = y;
                        scoreX(yl, xl) = errx;
                        scoreY(yl, xl) = erry;
                    }
                    else {
                        xl++;
                        errx = abs(xf - xl);
                        if (errx < scoreX(yl, xl) && erry < scoreY(yl, xl)) {
                            mapX(yl, xl) = x;
                            mapY(yl, xl) = y;
                            scoreX(yl, xl) = errx;
                            scoreY(yl, xl) = erry;
                        }
                        else {
                            yl++;
                            erry = abs(yf - yl);
                            if (errx < scoreX(yl, xl) && erry < scoreY(yl, xl)) {
                                mapX(yl, xl) = x;
                                mapY(yl, xl) = y;
                                scoreX(yl, xl) = errx;
                                scoreY(yl, xl) = erry;
                            }
                            else {
                                xl--;
                                errx = abs(xf - xl);
                                if (errx < scoreX(yl, xl) && erry < scoreY(yl, xl)) {
                                    mapX(yl, xl) = x;
                                    mapY(yl, xl) = y;
                                    scoreX(yl, xl) = errx;
                                    scoreY(yl, xl) = erry;
                                }
                            }
                        }
                    }
                }
            }
        }
        return {mapX, mapY};
    }

    void updateImageAndTimestamps(
        const double decay,
        const double gain,
        const int width,
        const Eigen::MatrixXi& undistortRectifyMap1,
        const Eigen::MatrixXi& undistortRectifyMap2,
        const dv::EventStore& events,
        Eigen::MatrixXd& image,
        vector<int64_t>& timestamps
    ) {
        // take every incoming event
        for (int i = 0; i < events.size(); i++) {
            auto ev = events[i];

            // undistort and rectify each individual event
            int x = undistortRectifyMap1(ev.y(), ev.x());
            int y = undistortRectifyMap2(ev.y(), ev.x());
            double val = image(y, x);

            // asynchronous low-pass filter
            // only update the filter when new events occur
            if ((ev.polarity() && val < 0.9) || (!ev.polarity() && val > 0.1)) {
                double diff = ev.polarity() ? gain : -gain;
                // timestamps are in microseconds, decay is in milliseconds
                double decayed = exp(1e-3 * (timestamps[width * y + x] - ev.timestamp()) / decay) * (val - 0.5);
                image(y, x) = decayed + diff + 0.5;
                timestamps[width * y + x] = ev.timestamp();
            }
        }
    }

    vector<tuple<int, int>> updateImageAndTimestampsReturnEvents(
        const double decay,
        const double gain,
        const int width,
        const Eigen::MatrixXi& undistortRectifyMap1,
        const Eigen::MatrixXi& undistortRectifyMap2,
        const Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic>& hotPixelMap,
        const dv::EventStore& events,
        Eigen::MatrixXd& image,
        vector<int64_t>& timestamps
    ) {
        vector<tuple<int, int>> rectifiedEvents;
        rectifiedEvents.reserve(events.size());

        for (size_t i = 0; i < events.size(); i++) {
            auto ev = events[i];

            int x = undistortRectifyMap1(ev.y(), ev.x());
            int y = undistortRectifyMap2(ev.y(), ev.x());

            // make sure indexing here is correct!
            if (hotPixelMap(y, x) > 0) {
                rectifiedEvents.push_back({x, y});
            }

            double val = image(y, x);

            if ((ev.polarity() && val < 0.9) || (!ev.polarity() && val > 0.1)) {
                double diff = ev.polarity() ? gain : -gain;
                // timestamps are in microseconds, decay is in milliseconds
                double decayed = exp(1e-3 * (timestamps[width * y + x] - ev.timestamp()) / decay) * (val - 0.5);
                image(y, x) = decayed + diff + 0.5;
                timestamps[width * y + x] = ev.timestamp();
            }
        }

        return rectifiedEvents;
    }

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
    ) {

        //dv::noise::BackgroundActivityNoiseFilter highPass(resolution, highPassMicroseconds*1us);
        //dv::noise::LowPassFilter lowPass(resolution, lowPassHz);

        /*
        auto hotPixelsX = cnpy::npy_load(hotPixelXFile);
        auto hotPixelsY = cnpy::npy_load(hotPixelYFile);
        cv::Mat mask(resolution, CV_8UC1, cv::Scalar(255));
        for(size_t i = 0; i < hotPixelsX.num_vals; i++) {
            int x = hotPixelsX.data<int>()[i];
            int y = hotPixelsY.data<int>()[i];
            mask.at<uchar>(x, y) = 0;
        }
        */
        //dv::EventMaskFilter maskFilter(mask);

        //dv::EventStore eventBuffer;

        // Initialize an accumulator with some resolution
        //dv::Accumulator accumulator(resolution);

        // Apply configuration, these values can be modified to taste
        //accumulator.setMinPotential(0.f);
        //accumulator.setMaxPotential(1.f);
        //accumulator.setNeutralPotential(0.5f);
        //accumulator.setEventContribution(accumulatorGain);
        //accumulator.setDecayFunction(dv::Accumulator::Decay::EXPONENTIAL);
        //accumulator.setDecayParam(1e3*accumulatorTimeConstant);
        //accumulator.setIgnorePolarity(false);
        //accumulator.setSynchronousDecay(false);

        Eigen::MatrixXf map1, map2;
        cv::cv2eigen(undistortRectifyMat1, map1);
        cv::cv2eigen(undistortRectifyMat2, map2);
        auto inverted = buildScatterIndex(map1, map2, resolution.height, resolution.width);
        Eigen::MatrixXi redistortRectifyMat1 = get<0>(inverted);
        Eigen::MatrixXi redistortRectifyMat2 = get<1>(inverted);

        //cout << "Image representation ready!" << endl;
        //sync_point.arrive_and_wait();

        //auto lastQPush = chrono::high_resolution_clock::now();

        while (true) {
            if (!incomingEvents.empty()) {
                auto rawEvents = incomingEvents.front();
                incomingEvents.pop();
                //highPass.accept(*rawEvents);
                //const auto high = highPass.generateEvents();
                //lowPass.accept(high);
                //const auto low = lowPass.generateEvents();
                //maskFilter.accept(*rawEvents);
                //const auto masked = maskFilter.generateEvents();

                updateImageAndTimestamps(
                    accumulatorTimeConstant,
                    accumulatorGain,
                    resolution.width,
                    ref(redistortRectifyMat1),
                    ref(redistortRectifyMat2),
                    rawEvents,
                    image,
                    timestamps);
            } else {
                this_thread::sleep_for(1ms);
            }
        }
    }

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
    ) {
        //dv::noise::BackgroundActivityNoiseFilter highPass(resolution, highPassMicroseconds*1us);
        //dv::noise::LowPassFilter lowPass(resolution, lowPassHz);

        auto hotPixelsX = cnpy::npy_load(hotPixelXFile);
        auto hotPixelsY = cnpy::npy_load(hotPixelYFile);
        Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic> hotPixelMap =
            Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic>::Ones(resolution.height, resolution.width);
        for(size_t i = 0; i < hotPixelsX.num_vals; i++) {
            int x = hotPixelsX.data<int>()[i];
            int y = hotPixelsY.data<int>()[i];
            hotPixelMap(x, y) = 0;
        }
        //dv::EventMaskFilter maskFilter(mask);

        vector<tuple<int, int>> eventBuffer(maxEventsInBuffer);
        int bufferIndex = 0;
        //vector<dv::IMU> imuBuffer;

        // Initialize an accumulator with some resolution
        //dv::Accumulator accumulator(resolution);

        // Apply configuration, these values can be modified to taste
        //accumulator.setMinPotential(0.f);
        //accumulator.setMaxPotential(1.f);
        //accumulator.setNeutralPotential(0.5f);
        //accumulator.setEventContribution(accumulatorGain);
        //accumulator.setDecayFunction(dv::Accumulator::Decay::EXPONENTIAL);
        //accumulator.setDecayParam(1e3*accumulatorTimeConstant);
        //accumulator.setIgnorePolarity(false);
        //accumulator.setSynchronousDecay(false);

        Eigen::MatrixXf map1, map2;
        cv::cv2eigen(undistortRectifyMat1, map1);
        cv::cv2eigen(undistortRectifyMat2, map2);
        auto inverted = buildScatterIndex(map1, map2, resolution.height, resolution.width);
        Eigen::MatrixXi redistortRectifyMat1 = get<0>(inverted);
        Eigen::MatrixXi redistortRectifyMat2 = get<1>(inverted);

        //cout << "Left camera ready!" << endl;
        //sync_point.arrive_and_wait();

        auto lastQPush = chrono::high_resolution_clock::now();

        while (true) {
            if (!incomingEvents.empty()) {
                auto rawEvents = incomingEvents.front();
                incomingEvents.pop();
                //highPass.accept(*rawEvents);
                //const auto high = highPass.generateEvents();
                //lowPass.accept(high);
                //const auto low = lowPass.generateEvents();
                //maskFilter.accept(*rawEvents);
                //const auto masked = maskFilter.generateEvents();

                auto rectifiedEvents = updateImageAndTimestampsReturnEvents(
                    accumulatorTimeConstant,
                    accumulatorGain,
                    resolution.width,
                    ref(redistortRectifyMat1),
                    ref(redistortRectifyMat2),
                    ref(hotPixelMap),
                    rawEvents,
                    image,
                    timestamps);

                for(auto ev : rectifiedEvents) {
                    eventBuffer[bufferIndex] = ev;
                    bufferIndex++;
                    bufferIndex %= maxEventsInBuffer;
                }
            } else {
                this_thread::sleep_for(1ms);
            }

            /*
            if (const auto imuBatch = camera->getNextImuBatch()) {
                imuBuffer.insert(imuBuffer.end(), imuBatch->begin(), imuBatch->end());
            }
            */

            auto now = chrono::high_resolution_clock::now();
            if (now - lastQPush > sendIntervalMilliseconds * 1ms) {
                outgoingEvents.push(eventBuffer);
                //eventBuffer = dv::EventStore();
                //bufferIndex = 0;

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

                //sync_point.arrive_and_wait();
                lastQPush = now;
            }
        }
    }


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
    ) {

        // initialize background activity and low-pass filter
        // low-pass filter compliments the mask filter in filtering out "hot" pixels
        dv::noise::BackgroundActivityNoiseFilter highPass(resolution, max(1, highPassMicroseconds)*1us);
        dv::noise::LowPassFilter lowPass(resolution, max(1.0, lowPassHz));

        // initialize a hot pixel filter if the filepaths are given
        cv::Mat hotPixelMap(resolution, CV_8UC1, cv::Scalar(255));
        if (hotPixelXFile.size() > 0 && hotPixelXFile.size() > 0) {
            auto hotPixelsX = cnpy::npy_load(hotPixelXFile);
            auto hotPixelsY = cnpy::npy_load(hotPixelYFile);
            for(size_t i = 0; i < hotPixelsX.num_vals; i++) {
                int x = hotPixelsX.data<int>()[i];
                int y = hotPixelsY.data<int>()[i];
                hotPixelMap.at<uchar>(x, y) = 0;
            }
        }
        dv::EventMaskFilter maskFilter(hotPixelMap);

        dv::visualization::EventVisualizer visualizer(resolution);
        visualizer.setBackgroundColor(dv::visualization::colors::black);
        visualizer.setPositiveColor(dv::visualization::colors::green);
        visualizer.setNegativeColor(dv::visualization::colors::blue);

        dv::EventStreamSlicer slicer;

        slicer.doEveryTimeInterval(readCameraMilliseconds*1ms,
            [
                &visualizer,
                &undistortRectifyMat1,
                &undistortRectifyMat2,
                &outgoingImages
            ](const dv::EventStore &events) {

            cv::Mat imageDistorted = visualizer.generateImage(events);
            cv::Mat image;
            cv::remap(imageDistorted, image, undistortRectifyMat1, undistortRectifyMat2, cv::INTER_LINEAR);

            outgoingImages.push(image);
        });


        while (true) {
            if (!incomingEvents.empty()) {
                auto events = incomingEvents.front();
                incomingEvents.pop();

                if (highPassMicroseconds > 0) {
                    highPass.accept(events);
                    events = highPass.generateEvents();
                }
                if (lowPassHz > 0) {
                    lowPass.accept(events);
                    events = lowPass.generateEvents();
                }
                if (hotPixelXFile.size() > 0) {
                    maskFilter.accept(events);
                    events = maskFilter.generateEvents();
                }
                slicer.accept(events);

            } else {
                this_thread::sleep_for(1ms);
            }
        }
    }
}