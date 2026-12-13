function run_iqa_batch(manifestPath, outputPath, workDir, metricCsv, progressEvery)
% Evaluate protected MATLAB IQA references for a newline-delimited image list.

arguments
    manifestPath (1,:) char
    outputPath (1,:) char
    workDir (1,:) char
    metricCsv (1,:) char
    progressEvery (1,1) double = 100
end

metrics = split(string(metricCsv), ',');
metrics = metrics(strlength(metrics) > 0);
supported = ["biqme", "pm25"];
if any(~ismember(metrics, supported))
    error('iqa:UnsupportedMetric', 'Unsupported MATLAB metric list: %s', metricCsv);
end

manifestFile = fopen(manifestPath, 'r', 'n', 'UTF-8');
if manifestFile < 0
    error('iqa:ManifestOpenFailed', 'Could not open manifest: %s', manifestPath);
end
manifestCleanup = onCleanup(@() fclose(manifestFile));
paths = textscan(manifestFile, '%s', 'Delimiter', '\n', 'Whitespace', '');
paths = paths{1};
clear manifestCleanup;

outputFile = fopen(outputPath, 'w', 'n', 'UTF-8');
if outputFile < 0
    error('iqa:OutputOpenFailed', 'Could not open output: %s', outputPath);
end
outputCleanup = onCleanup(@() fclose(outputFile));

fprintf(outputFile, 'path');
for metric = metrics'
    fprintf(outputFile, '\t%s', metric);
end
fprintf(outputFile, '\n');

oldDir = pwd;
directoryCleanup = onCleanup(@() cd(oldDir));
cd(workDir);

label = strjoin(upper(metrics), ' + ');
metricSeconds = zeros(1, numel(metrics));
batchStart = tic;
for index = 1:numel(paths)
    imagePath = paths{index};
    try
        image = imread(imagePath);
        scores = zeros(1, numel(metrics));
        for metricIndex = 1:numel(metrics)
            metricStart = tic;
            switch metrics(metricIndex)
                case "biqme"
                    scores(metricIndex) = BIQME(image);
                case "pm25"
                    scores(metricIndex) = PPPC(image);
            end
            metricSeconds(metricIndex) = metricSeconds(metricIndex) + toc(metricStart);
        end
    catch exception
        error('iqa:MetricFailure', ...
            'MATLAB IQA failed for %s: %s', imagePath, exception.message);
    end

    fprintf(outputFile, '%s', imagePath);
    fprintf(outputFile, '\t%.17g', scores);
    fprintf(outputFile, '\n');

    if progressEvery > 0 && ...
            (index == 1 || index == numel(paths) || mod(index, progressEvery) == 0)
        elapsed = toc(batchStart);
        rate = index / max(elapsed, eps);
        fprintf('[MATLAB] %s %d/%d | elapsed %.2fs | %.2f img/s | ETA %.1fs\n', ...
            label, index, numel(paths), elapsed, rate, (numel(paths) - index) / rate);
        drawnow;
    end
end

if progressEvery > 0 && numel(metrics) > 1
    for metricIndex = 1:numel(metrics)
        fprintf('[MATLAB] %s compute time excluding shared image reads: %.2fs\n', ...
            upper(metrics(metricIndex)), metricSeconds(metricIndex));
    end
end

clear directoryCleanup outputCleanup;
end
