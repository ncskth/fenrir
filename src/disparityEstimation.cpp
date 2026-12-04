#include <disparityEstimation.h>

namespace FenrirEyes
{
    using namespace chrono_literals;
    using namespace std;

    tuple<Eigen::MatrixXf, Eigen::MatrixXf> edgeKernels(int width
    ) {
        float sigma = width / 2.0;
        float s2 = sigma * sigma;
        float center = (width - 1) / 2.0;
        Eigen::MatrixXf kernelx(width, width);
        for (int i = 0; i < width; i++)
        {
            for (int j = 0; j < width; j++)
            {
                float x = i - center;
                float y = j - center;
                kernelx(i, j) = -x * exp(-0.5 * (x*x + y*y) / s2) / s2;
            }
        }
        Eigen::MatrixXf kernely = kernelx.transpose();
        return {kernelx, kernely};
    }

    bool isHorizontalEdge(
        const Eigen::MatrixX<int8_t>& img,
        const Eigen::MatrixXf& kernelx,
        const Eigen::MatrixXf& kernely,
        int y, int x
    ) {
        // make sure this didn't get flipped when refactoring into eigen!
        float dx = 0.0, dy = 0.0;
        int w2 = (kernelx.rows() - 1) / 2;
        for (int i = 0; i < kernelx.rows(); i++) {
            for (int j = 0; j < kernelx.cols(); j++) {
                int row = y + i - w2;
                int col = x + j - w2;
                float v = img(col, row);
                dx += kernelx(i, j) * v;
                dy += kernely(i, j) * v;
            }
        }
        // Horizontal edge => gradient mostly vertical => |dy| >> |dx|
        return abs(dy) > 4.0 * abs(dx);
    }

    StereoBlockMatch matchSingleBlock(
        // minimum variance scaled by 255*255
        const int64_t minVariance,
        // minimum correlation in (-1, 1)
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        const int64_t centerX,
        const int64_t centerY,
        const Eigen::MatrixXf& kernelx,
        const Eigen::MatrixXf& kernely,
        // left and right image have range [-128, 127]
        // but should be thought of as [-1, 1)
        const Eigen::MatrixX<int8_t>& leftImage,
        const Eigen::MatrixX<int8_t>& rightImage
    ) {
        const int64_t blockWidth = 2 * halfBlockWidth + 1;
        const int64_t blockHeight = 2 * halfBlockHeight + 1;
        const int64_t blockArea = blockWidth * blockHeight;
        const int64_t leftX = centerX - halfBlockWidth;
        const int64_t topY = centerY - halfBlockHeight;

        // Bounds check
        if (leftX < searchStart || topY < 0 ||
            leftX + blockWidth > leftImage.cols() ||
            topY + blockHeight > leftImage.rows())
        {
            return {centerX, centerY, -1};
        }

        // If the local neighborhood is a horizontal edge, stereo block matching will be unreliable
        if (isHorizontalEdge(leftImage, kernelx, kernely, centerX, centerY))
        {
            return {centerX, centerY, -1};
        }

        // Eigen matrices are column-major by default; cache a row-major copy
        // of the left patch once so the inner loops stay cache-friendly.
        // (Alternatively store the whole images as RowMajor and index directly.)
        //Eigen::Matrix<int8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        //    leftPatch(blockHeight, blockWidth);
        //for (int y = 0; y < blockHeight; y++)
        //    for (int x = 0; x < blockWidth; x++)
        //        leftPatch(y, x) = leftImage(topY + y, leftX + x);

        // Compute left mean and variance
        int64_t leftSum = 0, leftSumSq = 0;
        for (int y = 0; y < blockHeight; y++)
        {
            for (int x = 0; x < blockWidth; x++)
            {
                const int64_t val = (int64_t)leftImage(topY + y, leftX + x);
                leftSum += val;
                leftSumSq += val * val;
            }
        }
        //const double leftMean = leftSum / blockArea;
        const int64_t leftVariance = (leftSumSq - leftSum * leftSum / blockArea);

        if (leftVariance < minVariance * (blockArea - 1))
        {
            return {centerX, centerY, -1};
        }

        const int64_t maxDisparity = min((int64_t)searchStop, leftX + 1);
        if (maxDisparity < 0)
        {
            return {centerX, centerY, -1};
        }

        // Initial right patch at disparity 0 (direct element access)
        // Compute initial statistics
        int64_t rightSum = 0, rightSumSq = 0, sumXY = 0;
        for (int y = 0; y < blockHeight; y++)
        {
            for (int x = 0; x < blockWidth; x++)
            {
                const int64_t lv = (int64_t)leftImage(topY + y, leftX + x);
                const int64_t rv = (int64_t)rightImage(topY + y, leftX + x - searchStart);
                rightSum += rv;
                rightSumSq += rv * rv;
                sumXY += lv * rv;
            }
        }

        int64_t variance = (rightSumSq - rightSum * rightSum / blockArea);
        int64_t covariance = (sumXY - leftSum * rightSum / blockArea);

        double bestCorrelation = minCorrelation;
        int pixelDisparity = -1;

        if (variance > minVariance * (blockArea - 1))
        {
            double correlation = covariance / sqrt(leftVariance*variance);
            if (correlation > bestCorrelation)
            {
                bestCorrelation = correlation;
                pixelDisparity = searchStart;
            }
        }

        // Store last column sums for sliding window
        int64_t lastColSum = 0, lastColSqSum = 0;
        for (int y = 0; y < blockHeight; y++)
        {
            const int64_t val = (int64_t)rightImage(topY + y, leftX - searchStart + blockWidth - 1);
            lastColSum += val;
            lastColSqSum += val * val;
        }

        // Search disparities
        for (int disparity = searchStart + 1; disparity <= maxDisparity; disparity++)
        {
            const int rightX = leftX - disparity;
            if (rightX < 0 || rightX + blockWidth > rightImage.cols())
            {
                break;
            }

            // Compute new column sums
            int64_t newColSum = 0, newColSqSum = 0;
            for (int y = 0; y < blockHeight; y++)
            {
                const int64_t val = (int64_t)rightImage(topY + y, rightX);
                newColSum += val;
                newColSqSum += val * val;
            }

            // Update sliding statistics
            rightSum += newColSum - lastColSum;
            rightSumSq += newColSqSum - lastColSqSum;

            // Update last column for next iteration
            lastColSum = 0;
            lastColSqSum = 0;
            for (int y = 0; y < blockHeight; y++)
            {
                const int64_t val = (int64_t)rightImage(topY + y, rightX + blockWidth - 1);
                lastColSum += val;
                lastColSqSum += val * val;
            }

            // Compute covariance for current disparity
            sumXY = 0;
            for (int y = 0; y < blockHeight; y++)
            {
                for (int x = 0; x < blockWidth; x++)
                {
                    sumXY += ((int64_t)leftImage(topY + y, leftX + x)) * ((int64_t)rightImage(topY + y, rightX + x));
                }
            }

            variance = (rightSumSq - rightSum * rightSum / blockArea);
            covariance = (sumXY - leftSum * rightSum / blockArea);

            if (variance > minVariance * (blockArea - 1))
            {
                double correlation = covariance / sqrt(leftVariance*variance);
                if (correlation > bestCorrelation)
                {
                    bestCorrelation = correlation;
                    pixelDisparity = disparity;
                }
            }

        }
        StereoBlockMatch result = {centerX, centerY, pixelDisparity};

        return result;
    }

    vector<StereoBlockMatch> stereoBlockMatchingSequential(
        // minimum variance scaled by 255*255
        const int64_t minVariance,
        // minimum correlation in (-1, 1)
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        const Eigen::MatrixXf& kernelx,
        const Eigen::MatrixXf& kernely,
        const Eigen::MatrixX<int8_t>& leftImage,
        const Eigen::MatrixX<int8_t>& rightImage,
        const vector<tuple<int64_t, int64_t>> &centers,
        const int start,
        const int end
    ) {
        int numBlocks = end - start;
        vector<StereoBlockMatch> matches;
        matches.reserve(numBlocks);

        for (int i = start; i < end; i++)
        {
            matches.push_back(matchSingleBlock
            (
                minVariance,
                minCorrelation,
                halfBlockWidth,
                halfBlockHeight,
                searchStart,
                searchStop,
                get<0>(centers[i]),
                get<1>(centers[i]),
                kernelx,
                kernely,
                leftImage,
                rightImage));
        }

        return matches;
    }

    vector<vector<StereoBlockMatch>> stereoBlockMatchingParallel(
        const int64_t numThreads,
        // minimum variance scaled by 255*255
        const int64_t minVariance,
        // minimum correlation in (-1, 1)
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        const Eigen::MatrixXf& kernelx,
        const Eigen::MatrixXf& kernely,
        const Eigen::MatrixX<int8_t>& leftImage,
        const Eigen::MatrixX<int8_t>& rightImage,
        const vector<tuple<int64_t, int64_t>> &centers
    ) {
        size_t numBlocks = centers.size();
        vector<vector<StereoBlockMatch>> matches;
        matches.reserve(numThreads);
        vector<future<vector<StereoBlockMatch>>> futures;
        futures.reserve(numThreads);

        int blocksPerThread = numBlocks / numThreads;

        for (int i = 0; i < numThreads; i++)
        {
            int start = blocksPerThread * i;
            int end = min((int)numBlocks, blocksPerThread * (i + 1));
            futures.push_back
            (
                async(launch::async, [&]
                    {
                        return stereoBlockMatchingSequential
                        (
                            minVariance,
                            minCorrelation,
                            halfBlockWidth,
                            halfBlockHeight,
                            searchStart,
                            searchStop,
                            kernelx,
                            kernely,
                            leftImage,
                            rightImage,
                            centers,
                            start,
                            end
                        );
                    }
                )
            );
        }

        for (int i = 0; i < numThreads; i++)
        {
            auto theseMatches = futures[i].get();
            matches.push_back(theseMatches);
        }

        return matches;
    }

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
    ) {
        auto kernels = edgeKernels(min(2*halfBlockWidth, 2*halfBlockHeight));
        Eigen::MatrixXf kernelx = get<0>(kernels);
        Eigen::MatrixXf kernely = get<1>(kernels);

        while (true)
        {
            if (!incomingLeftEvents.empty())
            {
                vector<tuple<int64_t, int64_t>> centers = incomingLeftEvents.front();
                incomingLeftEvents.pop();
                int numEvents = incomingLeftEvents.size();

                vector<vector<StereoBlockMatch>> matchResult = stereoBlockMatchingParallel
                (
                    numThreads,
                    minVariance,
                    minCorrelation,
                    halfBlockWidth,
                    halfBlockHeight,
                    searchStart,
                    searchStop,
                    ref(kernelx),
                    ref(kernely),
                    ref(leftImage),
                    ref(rightImage),
                    ref(centers)
                );

                vector<StereoBlockMatch> result;
                result.reserve(numEvents);
                for(vector<StereoBlockMatch> outer : matchResult)
                {
                    for(StereoBlockMatch match : outer)
                    {
                        if(match.pixelDisparity > -1)
                        {
                            result.push_back(match);
                        }
                    }
                }

                outgoingEstimates.push(result);
            }
            else
            {
                this_thread::sleep_for(2ms);
            }
        }
    }
}