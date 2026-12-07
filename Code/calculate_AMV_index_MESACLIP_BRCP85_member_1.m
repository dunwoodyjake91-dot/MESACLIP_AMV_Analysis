%% Data source and output
% NSF NCAR GDEX dataset d651009, high-resolution CESM MESACLIP BRCP85
% Member 1 monthly SST, January 2006 through December 2100.
% https://gdex.ucar.edu/datasets/d651009/
% Save the calculated index beside the SST and salinity folders.

dataFolder = 'D:\AMO & NAO Anomoly Plot - NO MODIFY\DATA - NC Files\MESACLIP BRCP85 member 1 Ocean Monthly Files';
temperatureFiles = dir(fullfile(dataFolder, 'sea surafce temperature', '*.SST.*.nc'));
assert(numel(temperatureFiles) == 10, 'Expected 10 SST files. Found %d.', numel(temperatureFiles));

% The date ranges at the end of the filenames sort chronologically.
[~, chronologicalOrder] = sort({temperatureFiles.name});
temperatureFiles = temperatureFiles(chronologicalOrder);

%% Read the grid and define the averaging regions

firstTemperatureFile = fullfile(temperatureFiles(1).folder, temperatureFiles(1).name);
longitude = ncread(firstTemperatureFile, 'TLONG');
latitude = ncread(firstTemperatureFile, 'TLAT');
cellArea = ncread(firstTemperatureFile, 'TAREA');
longitude = mod(longitude + 180, 360) - 180;  % Negative longitude is west.

% Use the SST averaging regions from Chang et al. (2020), Figure 20.
validCellArea = isfinite(cellArea) & cellArea > 0;
northAtlantic = longitude >= -75 & longitude <= -7.5 & ...
                latitude >= 0 & latitude <= 60 & validCellArea;
nearGlobal = latitude >= -60 & latitude <= 60 & validCellArea;

%% Calculate the monthly AMV index

years = (2006:2100)';
monthlyAMV = NaN(12 * numel(years), 1);
monthNumber = 0;

for fileNumber = 1:numel(temperatureFiles)
    temperatureFile = fullfile(temperatureFiles(fileNumber).folder, ...
                               temperatureFiles(fileNumber).name);
    monthsInFile = numel(ncread(temperatureFile, 'time'));
    fprintf('Reading SST file %d of %d\n', fileNumber, numel(temperatureFiles));

    % Read up to 12 monthly maps per call to limit memory use.
    for firstMonthInBlock = 1:12:monthsInFile
        monthsInBlock = min(12, monthsInFile - firstMonthInBlock + 1);
        temperatureBlock = ncread(temperatureFile, 'SST', ...
            [1 1 firstMonthInBlock], [Inf Inf monthsInBlock]);

        for monthInBlock = 1:monthsInBlock
            surfaceTemperature = temperatureBlock(:, :, monthInBlock);
            validTemperature = isfinite(surfaceTemperature);
            atlanticCells = northAtlantic & validTemperature;
            nearGlobalCells = nearGlobal & validTemperature;
            monthNumber = monthNumber + 1;

            % Leave a month missing when either region has no usable SST.
            if any(atlanticCells(:)) && any(nearGlobalCells(:))
                atlanticMean = sum(double(surfaceTemperature(atlanticCells)) .* ...
                    cellArea(atlanticCells)) / sum(cellArea(atlanticCells));
                nearGlobalMean = sum(double(surfaceTemperature(nearGlobalCells)) .* ...
                    cellArea(nearGlobalCells)) / sum(cellArea(nearGlobalCells));
                monthlyAMV(monthNumber) = atlanticMean - nearGlobalMean;
            end
        end
    end
end

%% Calculate and save the annual AMV index

assert(monthNumber == numel(years) * 12, ...
    'Expected 1140 monthly SST records. Read %d.', monthNumber);

% Weight months using the model's 365-day calendar. Leave incomplete years
% missing so all annual values represent a full year.
daysPerMonth = [31 28 31 30 31 30 31 31 30 31 30 31]';
monthlyAMVByYear = reshape(monthlyAMV, 12, []);
annualAMV = (sum(monthlyAMVByYear .* daysPerMonth, 1) / 365)';
assert(any(isfinite(annualAMV)), 'No complete years were available to save.');
annualAMV = annualAMV - mean(annualAMV, 'omitnan');

outputFile = fullfile(dataFolder, 'AMV_index_MESACLIP_BRCP85_member_1.mat');
save(outputFile, 'years', 'monthlyAMV', 'annualAMV')
fprintf('Saved AMV index to:\n%s\n', outputFile);
fprintf('Complete years: %d of %d\n', nnz(isfinite(annualAMV)), numel(years));
