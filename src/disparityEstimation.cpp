#include <disparityEstimation.h>

namespace FenrirEyes
{
    using namespace chrono_literals;
    using namespace std;

    tuple<Eigen::MatrixXd, Eigen::MatrixXd> edgeKernels(int width) {
        double sigma = width / 2.0;
        double s2 = sigma * sigma;
        double center = (width - 1) / 2.0;
        Eigen::MatrixXd kernelx(width, width);
        for (int i = 0; i < width; i++) {
            for (int j = 0; j < width; j++) {
                double x = i - center;
                double y = j - center;
                kernelx(i, j) = -x * exp(-0.5 * (x*x + y*y) / s2) / s2;
            }
        }
        Eigen::MatrixXd kernely = kernelx.transpose();
        return {kernelx, kernely};
    }

    bool isHorizontalEdge(
        const Eigen::MatrixXd& img,
        const Eigen::MatrixXd& kernelx,
        const Eigen::MatrixXd& kernely,
        int y, int x)
    {
        // make sure this didn't get flipped when refactoring into eigen!
        double dx = 0.0, dy = 0.0;
        int w2 = (kernelx.rows() - 1) / 2;
        for (int i = 0; i < kernelx.rows(); i++) {
            for (int j = 0; j < kernelx.cols(); j++) {
                int row = y + i - w2;
                int col = x + j - w2;
                double v = img(col, row);
                dx += kernelx(i, j) * v;
                dy += kernely(i, j) * v;
            }
        }
        // Horizontal edge => gradient mostly vertical => |dy| >> |dx|
        return abs(dy) > 4.0 * abs(dx);
    }

    StereoBlockMatch matchSingleBlock(
        const double minVariance,
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        const int centerX,
        const int centerY,
        const Eigen::MatrixXd& kernelx,
        const Eigen::MatrixXd& kernely,
        const Eigen::MatrixXd& leftImage,
        const Eigen::MatrixXd& rightImage)
    {
        const int blockWidth = 2 * halfBlockWidth + 1;
        const int blockHeight = 2 * halfBlockHeight + 1;
        const int blockArea = blockWidth * blockHeight;
        const int leftX = centerX - halfBlockWidth;
        const int topY = centerY - halfBlockHeight;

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
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            leftPatch(blockHeight, blockWidth);
        for (int y = 0; y < blockHeight; y++)
            for (int x = 0; x < blockWidth; x++)
                leftPatch(y, x) = leftImage(topY + y, leftX + x);

        // Compute left mean and variance
        double leftSum = 0, leftSumSq = 0;
        for (int y = 0; y < blockHeight; y++)
        {
            for (int x = 0; x < blockWidth; x++)
            {
                const double val = leftPatch(y, x);
                leftSum += val;
                leftSumSq += val * val;
            }
        }
        //const double leftMean = leftSum / blockArea;
        const double leftVariance = (leftSumSq - leftSum * leftSum / blockArea) / (blockArea - 1);

        if (leftVariance < minVariance)
        {
            return {centerX, centerY, -1};
        }

        const int maxDisparity = min(searchStop, leftX + 1);
        if (maxDisparity < 0)
        {
            return {centerX, centerY, -1};
        }

        // Initial right patch at disparity 0 (direct element access)
        // Compute initial statistics
        double rightSum = 0, rightSumSq = 0, sumXY = 0;
        for (int y = 0; y < blockHeight; y++)
        {
            for (int x = 0; x < blockWidth; x++)
            {
                const double lv = leftPatch(y, x);
                const double rv = rightImage(topY + y, leftX + x - searchStart);
                rightSum += rv;
                rightSumSq += rv * rv;
                sumXY += lv * rv;
            }
        }

        double variance = (rightSumSq - rightSum * rightSum / blockArea) / (blockArea - 1);
        double covariance = (sumXY - leftSum * rightSum / blockArea) / (blockArea - 1);

        double bestCorrelation = minCorrelation;
        int pixelDisparity = -1;

        if (variance > minVariance)
        {
            const double correlation = covariance / sqrt(leftVariance * variance);
            if (correlation > bestCorrelation)
            {
                bestCorrelation = correlation;
                pixelDisparity = searchStart;
            }
        }

        // Store last column sums for sliding window
        double lastColSum = 0, lastColSqSum = 0;
        for (int y = 0; y < blockHeight; y++)
        {
            const double val = rightImage(topY + y, leftX - searchStart + blockWidth - 1);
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
            double newColSum = 0, newColSqSum = 0;
            for (int y = 0; y < blockHeight; y++)
            {
                const double val = rightImage(topY + y, rightX);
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
                const double val = rightImage(topY + y, rightX + blockWidth - 1);
                lastColSum += val;
                lastColSqSum += val * val;
            }

            // Compute covariance for current disparity
            sumXY = 0;
            for (int y = 0; y < blockHeight; y++)
            {
                for (int x = 0; x < blockWidth; x++)
                {
                    sumXY += leftPatch(y, x) * rightImage(topY + y, rightX + x);
                }
            }

            variance = (rightSumSq - rightSum * rightSum / blockArea) / (blockArea - 1);
            covariance = (sumXY - leftSum * rightSum / blockArea) / (blockArea - 1);

            if (variance > minVariance)
            {
                const double correlation = covariance / sqrt(leftVariance * variance);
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
        const double minVariance,
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        const Eigen::MatrixXd& kernelx,
        const Eigen::MatrixXd& kernely,
        const Eigen::MatrixXd& leftImage,
        const Eigen::MatrixXd& rightImage,
        const vector<tuple<int, int>> &centers,
        const int start,
        const int end)
    {
        int numBlocks = end - start;
        vector<StereoBlockMatch> matches;
        matches.reserve(numBlocks);

        for (int i = start; i < end; i++)
        {
            matches.push_back(matchSingleBlock(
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
        const int numThreads,
        const double minVariance,
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        const Eigen::MatrixXd& kernelx,
        const Eigen::MatrixXd& kernely,
        const Eigen::MatrixXd& leftImage,
        const Eigen::MatrixXd& rightImage,
        const vector<tuple<int, int>> &centers)
    {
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
            futures.push_back(
                async(launch::async, [&]
                    {
                        return stereoBlockMatchingSequential(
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
        const int numThreads,
        const double minVariance,
        const double minCorrelation,
        const int halfBlockWidth,
        const int halfBlockHeight,
        const int searchStart,
        const int searchStop,
        queue<vector<tuple<int, int>>> &incomingLeftEvents,
        Eigen::MatrixXd &leftImage,
        Eigen::MatrixXd &rightImage,
        queue<vector<StereoBlockMatch>> &outgoingEstimates
    ) {
        auto kernels = edgeKernels(min(2*halfBlockWidth, 2*halfBlockHeight));
        Eigen::MatrixXd kernelx = get<0>(kernels);
        Eigen::MatrixXd kernely = get<1>(kernels);

        while (true)
        {
            if (!incomingLeftEvents.empty())
            {
                vector<tuple<int, int>> centers = incomingLeftEvents.front();
                incomingLeftEvents.pop();
                int numEvents = incomingLeftEvents.size();

                vector<vector<StereoBlockMatch>> matchResult = stereoBlockMatchingParallel(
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
                    ref(centers));

                vector<StereoBlockMatch> result;
                result.reserve(numEvents);
                for(vector<StereoBlockMatch> outer : matchResult) {
                    for(StereoBlockMatch match : outer) {
                        if(match.pixelDisparity > -1) {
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