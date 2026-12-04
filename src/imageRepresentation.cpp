#include <imageRepresentation.h>

namespace FenrirEyes {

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

    void asyncLowPassImageRepresentation(
        const string serial,
        const cv::Size resolution,
        const int64_t decay,
        const int8_t gain,
        const cv::Mat undistortRectifyMat1,
        const cv::Mat undistortRectifyMat2,
        Eigen::MatrixX<int8_t>& image,
        vector<int64_t>& timestamps
    ) {

        // Open the stereo camera with camera names from calibration
        auto camera  = dv::io::camera::open(serial);

        // Make sure both cameras support event stream output, throw an error otherwise
        if (!camera->isEventStreamAvailable()) {
            throw dv::exceptions::RuntimeError("Input camera does not provide an event stream.");
        }

        Eigen::MatrixXf map1, map2;
        cv::cv2eigen(undistortRectifyMat1, map1);
        cv::cv2eigen(undistortRectifyMat2, map2);
        auto inverted = buildScatterIndex(map1, map2, resolution.height, resolution.width);
        Eigen::MatrixXi redistortRectifyMat1 = get<0>(inverted);
        Eigen::MatrixXi redistortRectifyMat2 = get<1>(inverted);

        while (camera->isRunning()) {
            if (const auto events = camera->getNextEventBatch()) {
                //auto events = incomingEvents.front();
                //incomingEvents.pop();

                // take every incoming event
                for (auto ev : *events) {
                    //auto ev = events[i];

                    // undistort and rectify each individual event
                    int x = redistortRectifyMat1(ev.y(), ev.x());
                    int y = redistortRectifyMat2(ev.y(), ev.x());

                    int8_t val = image(y, x);

                    // asynchronous low-pass filter
                    // only update the filter when new events occur
                    if ((ev.polarity() && val < 120) || (!ev.polarity() && val > -120)) {
                        int8_t diff = ev.polarity() ? gain : -gain;
                        // timestamps are in microseconds, decay is in microseconds
                        int64_t steps = (timestamps[resolution.width * y + x] - ev.timestamp()) / decay;
                        //int64_t factor = 1 << steps;
                        int8_t decayed = val >> steps;
                        image(y, x) = decayed + diff;
                        timestamps[resolution.width * y + x] = ev.timestamp();
                    }
                }
            } else {
                this_thread::sleep_for(1ms);
            }
        }
    }

    void asyncLowPassImageRepresentationReturnEvents(
        const string serial,
        const cv::Size resolution,
        const string hotPixelXFile,
        const string hotPixelYFile,
        const int eventDownsampling,
        const int64_t decay,
        const int8_t gain,
        const int sendIntervalMilliseconds,
        const int maxEventsInBuffer,
        const cv::Mat undistortRectifyMat1,
        const cv::Mat undistortRectifyMat2,
        queue<vector<tuple<int64_t, int64_t>>>& outgoingEvents,
        Eigen::MatrixX<int8_t>& image,
        vector<int64_t>& timestamps
    ) {

        // Open the stereo camera with camera names from calibration
        auto camera  = dv::io::camera::open(serial);

        // Make sure both cameras support event stream output, throw an error otherwise
        if (!camera->isEventStreamAvailable()) {
            throw dv::exceptions::RuntimeError("Input camera does not provide an event stream.");
        }

        auto hotPixelsX = cnpy::npy_load(hotPixelXFile);
        auto hotPixelsY = cnpy::npy_load(hotPixelYFile);
        Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic> hotPixelMap =
            Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic>::Ones(resolution.height, resolution.width);
        for(size_t i = 0; i < hotPixelsX.num_vals; i++) {
            int x = hotPixelsX.data<int>()[i];
            int y = hotPixelsY.data<int>()[i];
            hotPixelMap(x, y) = 0;
        }

        vector<tuple<int64_t, int64_t>> eventBuffer;
        eventBuffer.reserve(maxEventsInBuffer);
        int bufferIndex = 0;
        int eventIndex = 0;
        //vector<dv::IMU> imuBuffer;

        Eigen::MatrixXf map1, map2;
        cv::cv2eigen(undistortRectifyMat1, map1);
        cv::cv2eigen(undistortRectifyMat2, map2);
        auto inverted = buildScatterIndex(map1, map2, resolution.height, resolution.width);
        Eigen::MatrixXi redistortRectifyMat1 = get<0>(inverted);
        Eigen::MatrixXi redistortRectifyMat2 = get<1>(inverted);

        auto lastQPush = chrono::steady_clock::now();

        while (camera->isRunning()) {
            if (const auto events = camera->getNextEventBatch()) {
                //auto events = incomingEvents.front();
                //incomingEvents.pop();

                for (auto ev : *events) {
                    //auto ev = events[i];

                    int x = redistortRectifyMat1(ev.y(), ev.x());
                    int y = redistortRectifyMat2(ev.y(), ev.x());

                    // make sure indexing here is correct!
                    // filter out hot pixels
                    if (hotPixelMap(ev.y(), ev.x()) > 0) {
                        // downsample events uniformly
                        if (eventIndex % eventDownsampling == 0) {
                            // and then also clamp the size of the buffer
                            if (bufferIndex < maxEventsInBuffer) {
                                eventBuffer.push_back({x, y});
                                bufferIndex++;
                            } else {
                                eventBuffer[bufferIndex%maxEventsInBuffer] = {x, y};
                                bufferIndex++;
                            }
                        }
                        eventIndex++;
                    }

                    int8_t val = image(y, x);

                    // asynchronous low-pass filter
                    // only update the filter when new events occur
                    if ((ev.polarity() && val < 120) || (!ev.polarity() && val > -120)) {
                        int8_t diff = ev.polarity() ? gain : -gain;
                        // timestamps are in microseconds, decay is in microseconds
                        int64_t steps = (timestamps[resolution.width * y + x] - ev.timestamp()) / decay;
                        //int64_t factor = 1 << steps;
                        int8_t decayed = val >> steps;
                        image(y, x) = decayed + diff;
                        timestamps[resolution.width * y + x] = ev.timestamp();
                    }
                }
            } else {
                this_thread::sleep_for(1ms);
            }

            /*
            if (const auto imuBatch = camera->getNextImuBatch()) {
                imuBuffer.insert(imuBuffer.end(), imuBatch->begin(), imuBatch->end());
            }
            */

            auto now = chrono::steady_clock::now();
            if (now - lastQPush > sendIntervalMilliseconds * 1ms) {
                outgoingEvents.push(eventBuffer);

                eventBuffer.clear();
                bufferIndex = 0;
                eventIndex = 0;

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