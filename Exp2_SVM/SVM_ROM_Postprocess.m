%----------------------------------------------------------------------------
% Evaluates the direct/projected SVM ROMs and exports the tables and figures for the article.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [trainSummaryTable, testSummaryTable, combinedSummaryTable, ...
    paperLongTable, modelCostTable, results] = SVM_ROM_Postprocess(r_values)
%SVM_ROM_POSTPROCESS Evaluate direct/projected SVM ROMs.
%   All metrics and certificate applicability values are computed for the
%   direct and projected ROMs using the same D-based evaluation pipeline.
%   The exported tables report relative RKHS error, scaled by ||FOM||_RKHS.
%   The default reduced orders are r = 30, 100, and 200.

if nargin < 1 || isempty(r_values)
    r_values = [30 100 200];
end

validateattributes(r_values, {'numeric'}, ...
    {'vector', 'integer', 'positive', 'finite'}, mfilename, 'r_values');
r_values = unique(double(r_values(:).'), 'stable');

rootDir = fileparts(mfilename('fullpath'));
if isempty(rootDir)
    rootDir = pwd;
end

modelDir = fullfile(rootDir, 'train_svm', 'trained_model');
outputDir = fullfile(rootDir, 'Output');
figureDir = fullfile(outputDir, 'figures');
saveFigures = true;
saveSummary = true;
figureResolution = 200;
figureVisible = 'on';

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
if saveFigures && ~exist(figureDir, 'dir')
    mkdir(figureDir);
end

addpath(fullfile(rootDir, '..', 'Common'));

bundles = cell(numel(r_values), 1);
for idx = 1:numel(r_values)
    bundles{idx} = loadRomBundle(modelDir, r_values(idx));
end

firstModels = bundles{1}.savedModels;
validateFOM(firstModels, r_values(1));
classesRef = double(firstModels.FOM.classes(:));
[trainZ, trainLabelsRaw, testZ, testLabelsRaw] = ...
    loadEvaluationData(rootDir, bundles{1});
trainLabels = normalizeLabels(trainLabelsRaw, classesRef);
testLabels = normalizeLabels(testLabelsRaw, classesRef);

if numel(trainZ) ~= numel(trainLabels)
    error('Training samples (%d) and labels (%d) have different lengths.', ...
        numel(trainZ), numel(trainLabels));
end
if numel(testZ) ~= numel(testLabels)
    error('Test samples (%d) and labels (%d) have different lengths.', ...
        numel(testZ), numel(testLabels));
end

fprintf('\nSVM ROM direct/projection postprocessing\n');
fprintf('    reduced orders : %s\n', mat2str(r_values));
fprintf('    train samples  : %d\n', numel(trainZ));
fprintf('    test samples   : %d\n\n', numel(testZ));

results = struct;
plotEntries = cell(numel(r_values), 1);

for idx = 1:numel(r_values)
    r = r_values(idx);
    savedModels = bundles{idx}.savedModels;

    validateFOM(savedModels, r);
    validateDirectModel(savedModels, r);
    validateProjectedModel(savedModels, r);

    classes = double(savedModels.FOM.classes(:));
    if ~isequal(classes, classesRef)
        error('Class ordering in the r=%d bundle differs from the first bundle.', r);
    end

    gammaVal = double(savedModels.FOM.gamma_val);
    intercept = double(savedModels.FOM.intercept);
    xi = @(z, w) exp(-gammaVal .* abs(z - w).^2);

    directModel = prepareDirectModel( ...
        savedModels.NoTransform, savedModels.FOM, xi, r);
    projectionModel = prepareProjectedModel(savedModels.GMTProj, r);

    directRKHSError = computeRKHSError(savedModels.FOM, directModel, xi);
    projectionRKHSError = computeRKHSError(savedModels.FOM, projectionModel, xi);
    fomRKHSNorm = computeFOMRKHSNorm(savedModels.FOM, xi);
    directRelativeRKHSError = directRKHSError / fomRKHSNorm;
    projectionRelativeRKHSError = projectionRKHSError / fomRKHSNorm;

    trainFOM = evaluateFOMSplit(trainZ, trainLabels, savedModels.FOM, ...
        xi, intercept, classes);
    testFOM = evaluateFOMSplit(testZ, testLabels, savedModels.FOM, ...
        xi, intercept, classes);

    directTrain = evaluateReducedSplit(trainFOM, directModel, xi, ...
        intercept, classes, directRKHSError);
    directTest = evaluateReducedSplit(testFOM, directModel, xi, ...
        intercept, classes, directRKHSError);
    projectionTrain = evaluateReducedSplit(trainFOM, projectionModel, xi, ...
        intercept, classes, projectionRKHSError);
    projectionTest = evaluateReducedSplit(testFOM, projectionModel, xi, ...
        intercept, classes, projectionRKHSError);

    verifyApplicability(r, 'train', 'Direct', directTrain);
    verifyApplicability(r, 'test', 'Direct', directTest);
    verifyApplicability(r, 'train', 'Projection', projectionTrain);
    verifyApplicability(r, 'test', 'Projection', projectionTest);

    entry = struct;
    entry.r = r;
    entry.fom.rkhsNorm = fomRKHSNorm;
    entry.fom.train = trainFOM;
    entry.fom.test = testFOM;
    entry.direct.rkhsError = directRKHSError;
    entry.direct.relativeRKHSError = directRelativeRKHSError;
    entry.direct.legacyEquivalenceError = directModel.legacyEquivalenceError;
    entry.direct.train = directTrain;
    entry.direct.test = directTest;
    entry.projection.rkhsError = projectionRKHSError;
    entry.projection.relativeRKHSError = projectionRelativeRKHSError;
    entry.projection.train = projectionTrain;
    entry.projection.test = projectionTest;

    plotEntries{idx} = entry;
    results.(matlab.lang.makeValidName(sprintf('r%d', r))) = entry;

    saveIndividualFigure(figureDir, figureVisible, figureResolution, ...
        entry, 'direct', 'train', saveFigures);
    saveIndividualFigure(figureDir, figureVisible, figureResolution, ...
        entry, 'direct', 'test', saveFigures);
    saveIndividualFigure(figureDir, figureVisible, figureResolution, ...
        entry, 'projection', 'train', saveFigures);
    saveIndividualFigure(figureDir, figureVisible, figureResolution, ...
        entry, 'projection', 'test', saveFigures);
end

trainSummaryTable = createSplitSummaryTable(plotEntries, 'train');
testSummaryTable = createSplitSummaryTable(plotEntries, 'test');
combinedSummaryTable = createCombinedSummaryTable(plotEntries);
paperLongTable = createPaperLongTable(plotEntries);
modelCostTable = createModelCostTable(firstModels.FOM, r_values);

fprintf('\nTraining summary\n');
disp(trainSummaryTable);
fprintf('\nTest summary\n');
disp(testSummaryTable);
fprintf('\nCombined train/test summary\n');
disp(combinedSummaryTable);
fprintf('\nPaper long-format table (%d numerical rows)\n', ...
    height(paperLongTable));
disp(paperLongTable);
fprintf('\nStorage/cost panel (3 rows)\n');
disp(modelCostTable);
totalLatexRows = height(paperLongTable) + height(modelCostTable);
expectedLatexRows = 2 * (1 + 2 * numel(r_values)) + 3;
fprintf('    total LaTeX data rows = %d\n\n', totalLatexRows);

if totalLatexRows ~= expectedLatexRows
    error('Expected %d LaTeX data rows but generated %d.', ...
        expectedLatexRows, totalLatexRows);
end
if isequal(r_values, [30 100 200]) && totalLatexRows ~= 17
    error('The manuscript table for r=[30 100 200] must contain 17 data rows.');
end

directCombinedFig = createCombinedFigure(figureVisible, plotEntries, 'direct');
projectionCombinedFig = createCombinedFigure(figureVisible, plotEntries, 'projection');

if saveFigures
    saveFigurePair(directCombinedFig, figureDir, ...
        'svm_direct_certificate_train_test_combined', figureResolution);
    saveFigurePair(projectionCombinedFig, figureDir, ...
        'svm_projection_certificate_train_test_combined', figureResolution);
end

rTag = sprintf('r%d_', r_values);
rTag(end) = [];

if saveSummary
    trainSummaryFile = fullfile(outputDir, ...
        sprintf('svm_postprocess_train_%s.csv', rTag));
    testSummaryFile = fullfile(outputDir, ...
        sprintf('svm_postprocess_test_%s.csv', rTag));
    combinedSummaryFile = fullfile(outputDir, ...
        sprintf('svm_postprocess_combined_%s.csv', rTag));
    paperLongFile = fullfile(outputDir, ...
        sprintf('svm_postprocess_paper_long_%s.csv', rTag));
    modelCostFile = fullfile(outputDir, ...
        sprintf('svm_postprocess_model_cost_%s.csv', rTag));
    resultsFile = fullfile(outputDir, ...
        sprintf('svm_postprocess_results_%s.mat', rTag));

    writetable(trainSummaryTable, trainSummaryFile);
    writetable(testSummaryTable, testSummaryFile);
    writetable(combinedSummaryTable, combinedSummaryFile);
    writetable(paperLongTable, paperLongFile);
    writetable(modelCostTable, modelCostFile);
    save(resultsFile, 'trainSummaryTable', 'testSummaryTable', ...
        'combinedSummaryTable', 'paperLongTable', 'modelCostTable', ...
        'results', 'r_values');

    fprintf('\nPostprocessing files written:\n');
    fprintf('    train table      : %s\n', trainSummaryFile);
    fprintf('    test table       : %s\n', testSummaryFile);
    fprintf('    combined table   : %s\n', combinedSummaryFile);
    fprintf('    paper long table : %s\n', paperLongFile);
    fprintf('    model cost table : %s\n', modelCostFile);
    fprintf('    results          : %s\n', resultsFile);
end

if saveFigures
    fprintf('    figures          : %s\n', figureDir);
end
end

%% ------------------------------------------------------------------------
function bundle = loadRomBundle(modelDir, r)
modelFile = fullfile(modelDir, sprintf('svm_roms_r%d.mat', r));
if ~isfile(modelFile)
    error('Missing ROM bundle for r=%d: %s', r, modelFile);
end

bundle = load(modelFile);
if ~isfield(bundle, 'savedModels')
    error('The r=%d bundle does not contain savedModels: %s', r, modelFile);
end
end

%% ------------------------------------------------------------------------
function validateFOM(savedModels, r)
if ~isfield(savedModels, 'FOM')
    error('The r=%d bundle has no savedModels.FOM.', r);
end

required = {'coeffs', 'lambda', 'intercept', 'gamma_val', 'classes'};
for idx = 1:numel(required)
    if ~isfield(savedModels.FOM, required{idx})
        error('The r=%d FOM is missing field %s.', r, required{idx});
    end
end

if numel(savedModels.FOM.classes) ~= 2
    error('The r=%d bundle must contain exactly two classes.', r);
end
end

%% ------------------------------------------------------------------------
function validateDirectModel(savedModels, r)
if ~isfield(savedModels, 'NoTransform')
    error(['The r=%d bundle has no savedModels.NoTransform. Recompute the ' ...
        'direct ROM before running this postprocess.'], r);
end

directModel = savedModels.NoTransform;
if hasLegacyDirectRepresentation(directModel)
    required = {'coeffs', 'lambda', 'GMT_res', 'GMT_lamb'};
    for idx = 1:numel(required)
        if ~isfield(directModel, required{idx})
            error('The r=%d direct ROM is missing field %s.', r, required{idx});
        end
    end
    if numel(directModel.coeffs) ~= r || numel(directModel.lambda) ~= r
        error('The r=%d direct ROM has inconsistent kernel-slice dimensions.', r);
    end
else
    validateGMTRepresentation(directModel, r, 'direct');
end
end

%% ------------------------------------------------------------------------
function validateProjectedModel(savedModels, r)
if ~isfield(savedModels, 'GMTProj')
    error('The r=%d bundle has no savedModels.GMTProj.', r);
end
validateGMTRepresentation(savedModels.GMTProj, r, 'projected');
end

%% ------------------------------------------------------------------------
function validateGMTRepresentation(model, r, modelName)
required = {'coeffs', 'gmt_coeffs_tight', 'gmt_lambda_tight'};
for idx = 1:numel(required)
    if ~isfield(model, required{idx})
        error('The r=%d %s ROM is missing field %s.', ...
            r, modelName, required{idx});
    end
end

if numel(model.coeffs) ~= r
    error('The r=%d %s ROM contains %d coefficients.', ...
        r, modelName, numel(model.coeffs));
end
end

%% ------------------------------------------------------------------------
function [trainZ, trainLabels, testZ, testLabels] = ...
    loadEvaluationData(rootDir, fallbackBundle)

trainSamplesFile = findDataFile(rootDir, 'train_samples.mat');
trainLabelsFile = findDataFile(rootDir, 'train_labels.mat');
testSamplesFile = findDataFile(rootDir, 'test_samples.mat');
testLabelsFile = findDataFile(rootDir, 'test_labels.mat');

if isempty(trainSamplesFile) || isempty(trainLabelsFile)
    error(['Training data files were not found. Expected train_samples.mat ' ...
        'and train_labels.mat in the project root or data/ folder.']);
end

trainZ = samplesToComplex( ...
    loadMatVariable(trainSamplesFile, 'train_samples'), 'training');
trainLabels = double(loadMatVariable(trainLabelsFile, 'train_labels'));

if ~isempty(testSamplesFile) && ~isempty(testLabelsFile)
    testZ = samplesToComplex( ...
        loadMatVariable(testSamplesFile, 'test_samples'), 'test');
    testLabels = double(loadMatVariable(testLabelsFile, 'test_labels'));
elseif isfield(fallbackBundle, 'experimentData') && ...
        isfield(fallbackBundle.experimentData, 'te_samples') && ...
        isfield(fallbackBundle.experimentData, 'te_labels')
    testZ = samplesToComplex(fallbackBundle.experimentData.te_samples, 'test');
    testLabels = double(fallbackBundle.experimentData.te_labels);
    fprintf(['Test MAT files were not found; using te_samples/te_labels ' ...
        'stored in the ROM bundle.\n']);
else
    error(['Test data files were not found and the ROM bundle does not ' ...
        'contain experimentData.te_samples/te_labels.']);
end

trainZ = trainZ(:);
trainLabels = trainLabels(:);
testZ = testZ(:);
testLabels = testLabels(:);
end

%% ------------------------------------------------------------------------
function filePath = findDataFile(rootDir, fileName)
candidates = { ...
    fullfile(rootDir, fileName), ...
    fullfile(rootDir, 'data', fileName)};

filePath = '';
for idx = 1:numel(candidates)
    if isfile(candidates{idx})
        filePath = candidates{idx};
        return;
    end
end
end

%% ------------------------------------------------------------------------
function value = loadMatVariable(filePath, preferredName)
data = load(filePath);
if isfield(data, preferredName)
    value = data.(preferredName);
    return;
end

names = fieldnames(data);
numericNames = {};
for idx = 1:numel(names)
    candidate = data.(names{idx});
    if isnumeric(candidate) || islogical(candidate)
        numericNames{end + 1} = names{idx}; %#ok<AGROW>
    end
end

if isscalar(numericNames)
    value = data.(numericNames{1});
else
    error('Could not identify variable %s in %s. Numeric variables found: %s', ...
        preferredName, filePath, strjoin(numericNames, ', '));
end
end

%% ------------------------------------------------------------------------
function z = samplesToComplex(samples, splitName)
samples = double(samples);
if isvector(samples)
    z = samples(:);
elseif size(samples, 2) == 2
    z = samples(:, 1) + 1i * samples(:, 2);
elseif size(samples, 1) == 2
    z = samples(1, :).'+ 1i * samples(2, :).';
else
    error(['The %s samples must be a complex vector, an N-by-2 matrix, ' ...
        'or a 2-by-N matrix.'], splitName);
end
end

%% ------------------------------------------------------------------------
function labels = normalizeLabels(labels, classes)
labels = double(labels(:));
classes = double(classes(:));
if any(classes == -1) && any(classes == 1) && any(labels == 0)
    labels(labels == 0) = -1;
elseif any(classes == 0) && any(classes == 1) && any(labels == -1)
    labels(labels == -1) = 0;
end
end

%% ------------------------------------------------------------------------
function model = prepareDirectModel(storedModel, fom, xi, r)
if hasLegacyDirectRepresentation(storedModel)
    model = struct;
    model.methodName = 'Direct';
    model.evaluationMode = 'gmt';
    model.gmt_coeffs_tight = storedModel.GMT_res;
    model.gmt_lambda_tight = storedModel.GMT_lamb;
    model.coeffs = projectionCoefficients( ...
        fom, xi, model.gmt_coeffs_tight, model.gmt_lambda_tight, r);
    [model.kernelRes, model.kernelLambda] = ...
        gmtToKernelSliceRepresentation(model, r, 'Direct');

    legacyError = real(RKHSErrKerSlice( ...
        storedModel.coeffs(:), storedModel.lambda(:), ...
        model.kernelRes, model.kernelLambda, xi));
    if legacyError > 1e-7
        error(['The legacy direct kernel model is not the RKHS projection ' ...
            'onto its stored GMT basis (error %.3e).'], legacyError);
    end
    model.legacyEquivalenceError = legacyError;
else
    model = prepareGMTReducedModel(storedModel, r, 'Direct');
    model.legacyEquivalenceError = NaN;
end
end

%% ------------------------------------------------------------------------
function model = prepareProjectedModel(storedModel, r)
model = prepareGMTReducedModel(storedModel, r, 'Projection');
end

%% ------------------------------------------------------------------------
function model = prepareGMTReducedModel(storedModel, r, methodName)
model = struct;
model.methodName = methodName;
model.evaluationMode = 'gmt';
model.coeffs = storedModel.coeffs(:);
model.gmt_coeffs_tight = storedModel.gmt_coeffs_tight;
model.gmt_lambda_tight = storedModel.gmt_lambda_tight;
[model.kernelRes, model.kernelLambda] = ...
    gmtToKernelSliceRepresentation(storedModel, r, methodName);
end

%% ------------------------------------------------------------------------
function tf = hasLegacyDirectRepresentation(model)
tf = isfield(model, 'GMT_res') || isfield(model, 'GMT_lamb');
end

%% ------------------------------------------------------------------------
function coeffs = projectionCoefficients(fom, xi, gmtCoeffs, gmtLambda, r)
coeffs = zeros(r, 1);
for idx = 1:r
    coeffs(idx) = RKHS_inner_SVM(xi, fom.coeffs(:), fom.lambda(:), ...
        gmtCoeffs{idx}, gmtLambda{idx});
end
end

%% ------------------------------------------------------------------------
function [kernelRes, kernelLambda] = ...
    gmtToKernelSliceRepresentation(model, r, methodName)

coeffs = model.coeffs(:);
if numel(coeffs) ~= r
    error('%s ROM has %d coefficients, expected %d.', ...
        methodName, numel(coeffs), r);
end
if numel(model.gmt_coeffs_tight) < r
    error('%s GMT basis contains fewer than r basis functions.', methodName);
end

kernelRes = zeros(r, 1, 'like', coeffs);
for idx = 1:r
    basisCoeffs = model.gmt_coeffs_tight{idx};
    basisCoeffs = basisCoeffs(:);
    if numel(basisCoeffs) < idx
        error('%s GMT basis function %d has insufficient coefficients.', ...
            methodName, idx);
    end
    kernelRes(1:idx) = kernelRes(1:idx) + ...
        coeffs(idx) .* basisCoeffs(1:idx);
end

kernelLambda = model.gmt_lambda_tight{end};
kernelLambda = kernelLambda(:);
if numel(kernelLambda) ~= r
    error('%s ROM has %d coefficients but %d final centers.', ...
        methodName, r, numel(kernelLambda));
end
end

%% ------------------------------------------------------------------------
function rkhsError = computeRKHSError(fom, model, xi)
rkhsError = real(RKHSErrKerSlice( ...
    fom.coeffs(:), fom.lambda(:), ...
    model.kernelRes(:), model.kernelLambda(:), xi));
rkhsError = max(0, double(rkhsError));
end

%% ------------------------------------------------------------------------
function fomRKHSNorm = computeFOMRKHSNorm(fom, xi)
fomRKHSNorm = real(RKHS_inner_SVM( ...
    xi, fom.coeffs(:), fom.lambda(:), fom.coeffs(:), fom.lambda(:)));
fomRKHSNorm = sqrt(max(0, double(fomRKHSNorm)));
if ~(isfinite(fomRKHSNorm) && fomRKHSNorm > 0)
    error('Cannot compute relative RKHS error because ||FOM||_RKHS is %.16g.', ...
        fomRKHSNorm);
end
end

%% ------------------------------------------------------------------------
function split = evaluateFOMSplit(z, labels, fom, xi, intercept, classes)
z = z(:);
labels = labels(:);
gFOM = eval_kernel_model(xi, fom.coeffs, fom.lambda, z);
gFOM = gFOM(:);
decisionFOM = real(gFOM + intercept);

split = struct;
split.z = z;
split.labels = labels;
split.gFOM = gFOM;
split.decisionFOM = decisionFOM;
split.predictionFOM = labelsFromDecision(decisionFOM, classes);
split.accuracyFOM = mean(split.predictionFOM == labels);
end

%% ------------------------------------------------------------------------
function split = evaluateReducedSplit(fomSplit, model, xi, intercept, ...
    classes, rkhsError)

z = fomSplit.z;
gROM = eval_kernel_model_GMT_SVM(z, model.coeffs, ...
    model.gmt_coeffs_tight, model.gmt_lambda_tight, xi);
gROM = gROM(:);
decisionROM = real(gROM + intercept);
pointwiseDecisionError = abs(fomSplit.decisionFOM - decisionROM);
projectionFactor = computeProjectionFactor(z, model, xi);
greenBound = rkhsError .* projectionFactor;

blackMask = abs(decisionROM) > rkhsError;
greenMask = abs(decisionROM) > greenBound;
cyanMask = abs(decisionROM) > pointwiseDecisionError;
mismatchMask = sign(decisionROM) ~= sign(fomSplit.decisionFOM);

split = struct;
split.z = z;
split.labels = fomSplit.labels;
split.gFOM = fomSplit.gFOM;
split.gROM = gROM;
split.decisionFOM = fomSplit.decisionFOM;
split.decisionROM = decisionROM;
split.pointwiseDecisionError = pointwiseDecisionError;
split.projectionFactor = projectionFactor;
split.greenBound = greenBound;
split.blackMask = blackMask;
split.greenMask = greenMask;
split.cyanMask = cyanMask;
split.mismatchMask = mismatchMask;
split.accuracyFOM = fomSplit.accuracyFOM;
split.accuracyROM = mean(labelsFromDecision(decisionROM, classes) == fomSplit.labels);
split.maxPointwiseError = max(pointwiseDecisionError);
split.blackPct = applicabilityPercent(blackMask);
split.greenPct = applicabilityPercent(greenMask);
split.cyanPct = applicabilityPercent(cyanMask);
split.blackSignViolations = sum(blackMask & mismatchMask);
split.greenSignViolations = sum(greenMask & mismatchMask);
split.cyanSignViolations = sum(cyanMask & mismatchMask);
end

%% ------------------------------------------------------------------------
function projectionFactor = computeProjectionFactor(z, model, xi)
phi = RKHS_eval_basis_SVM(z, xi, ...
    model.gmt_coeffs_tight, model.gmt_lambda_tight);
energy = sum(abs(phi).^2, 2);

% The normalized RBF kernel satisfies xi(z,z)=1.
energy = min(max(real(energy), 0), 1);
projectionFactor = sqrt(1 - energy);
end

%% ------------------------------------------------------------------------
function pct = applicabilityPercent(mask)
pct = 100 * nnz(mask) / numel(mask);
end

%% ------------------------------------------------------------------------
function verifyApplicability(r, splitName, methodName, split)
if any(split.blackMask & ~split.greenMask)
    error(['Applicability inconsistency for %s r=%d on %s: every sample ' ...
        'above the uniform bound must also satisfy the projective bound.'], ...
        methodName, r, splitName);
end

if split.blackPct ~= applicabilityPercent(split.blackMask) || ...
        split.greenPct ~= applicabilityPercent(split.greenMask) || ...
        split.cyanPct ~= applicabilityPercent(split.cyanMask)
    error('Applicability percentage calculation failed for %s r=%d on %s.', ...
        methodName, r, splitName);
end

if split.cyanSignViolations > 0
    warning('SVM_ROM_PostprocessFULL:CyanCertificate', ...
        ['%s r=%d on %s has %d ideal-pointwise sign mismatch(es). ' ...
        'Check zero or near-zero decision values.'], ...
        methodName, r, splitName, split.cyanSignViolations);
end

fprintf(['    %-10s r=%d %-5s applicability: uniform %6.2f%% | ' ...
    'projective %6.2f%% | ideal %6.2f%%\n'], ...
    methodName, r, splitName, split.blackPct, split.greenPct, split.cyanPct);
end

%% ------------------------------------------------------------------------
function labels = labelsFromDecision(decisionValues, classes)
labels = classes(1) * ones(numel(decisionValues), 1);
labels(decisionValues > 0) = classes(2);
end

%% ------------------------------------------------------------------------
function summaryTable = createSplitSummaryTable(entries, splitName)
nRows = 1 + 2 * numel(entries);
model = strings(nRows, 1);
method = strings(nRows, 1);
rValue = NaN(nRows, 1);
accuracy = NaN(nRows, 1);
relativeRKHSError = NaN(nRows, 1);
maxPointwiseError = NaN(nRows, 1);
uniformApplicabilityPct = NaN(nRows, 1);
projectiveApplicabilityPct = NaN(nRows, 1);
idealPointwiseApplicabilityPct = NaN(nRows, 1);

model(1) = "G";
method(1) = "FOM";
accuracy(1) = entries{1}.fom.(splitName).accuracyFOM;
relativeRKHSError(1) = 0;
maxPointwiseError(1) = 0;

row = 2;
for idx = 1:numel(entries)
    entry = entries{idx};

    model(row) = "G_" + string(entry.r) + "_direct";
    method(row) = "Direct";
    rValue(row) = entry.r;
    accuracy(row) = entry.direct.(splitName).accuracyROM;
    relativeRKHSError(row) = entry.direct.relativeRKHSError;
    maxPointwiseError(row) = entry.direct.(splitName).maxPointwiseError;
    uniformApplicabilityPct(row) = entry.direct.(splitName).blackPct;
    projectiveApplicabilityPct(row) = entry.direct.(splitName).greenPct;
    idealPointwiseApplicabilityPct(row) = entry.direct.(splitName).cyanPct;
    row = row + 1;

    model(row) = "G_" + string(entry.r) + "_projection";
    method(row) = "Projection";
    rValue(row) = entry.r;
    accuracy(row) = entry.projection.(splitName).accuracyROM;
    relativeRKHSError(row) = entry.projection.relativeRKHSError;
    maxPointwiseError(row) = entry.projection.(splitName).maxPointwiseError;
    uniformApplicabilityPct(row) = entry.projection.(splitName).blackPct;
    projectiveApplicabilityPct(row) = entry.projection.(splitName).greenPct;
    idealPointwiseApplicabilityPct(row) = entry.projection.(splitName).cyanPct;
    row = row + 1;
end

summaryTable = table(model, method, rValue, accuracy, relativeRKHSError, ...
    maxPointwiseError, uniformApplicabilityPct, ...
    projectiveApplicabilityPct, idealPointwiseApplicabilityPct, ...
    'VariableNames', {'Model', 'Method', 'r', 'Accuracy', 'RelativeRKHSError', ...
    'MaxPointwiseError', 'UniformApplicabilityPct', ...
    'ProjectiveApplicabilityPct', 'IdealPointwiseApplicabilityPct'});
end

%% ------------------------------------------------------------------------
function summaryTable = createCombinedSummaryTable(entries)
nRows = 1 + 2 * numel(entries);
model = strings(nRows, 1);
method = strings(nRows, 1);
rValue = NaN(nRows, 1);
accuracyTraining = NaN(nRows, 1);
accuracyTest = NaN(nRows, 1);
relativeRKHSError = NaN(nRows, 1);
maxPointwiseErrorTrain = NaN(nRows, 1);
maxPointwiseErrorTest = NaN(nRows, 1);
uniformTrainPct = NaN(nRows, 1);
projectiveTrainPct = NaN(nRows, 1);
idealTrainPct = NaN(nRows, 1);
uniformTestPct = NaN(nRows, 1);
projectiveTestPct = NaN(nRows, 1);
idealTestPct = NaN(nRows, 1);

model(1) = "G";
method(1) = "FOM";
accuracyTraining(1) = entries{1}.fom.train.accuracyFOM;
accuracyTest(1) = entries{1}.fom.test.accuracyFOM;
relativeRKHSError(1) = 0;
maxPointwiseErrorTrain(1) = 0;
maxPointwiseErrorTest(1) = 0;

row = 2;
for idx = 1:numel(entries)
    entry = entries{idx};
    methodKeys = {'direct', 'projection'};
    methodLabels = ["Direct", "Projection"];

    for methodIdx = 1:2
        key = methodKeys{methodIdx};
        current = entry.(key);

        model(row) = "G_" + string(entry.r) + "_" + lower(methodLabels(methodIdx));
        method(row) = methodLabels(methodIdx);
        rValue(row) = entry.r;
        accuracyTraining(row) = current.train.accuracyROM;
        accuracyTest(row) = current.test.accuracyROM;
        relativeRKHSError(row) = current.relativeRKHSError;
        maxPointwiseErrorTrain(row) = current.train.maxPointwiseError;
        maxPointwiseErrorTest(row) = current.test.maxPointwiseError;
        uniformTrainPct(row) = current.train.blackPct;
        projectiveTrainPct(row) = current.train.greenPct;
        idealTrainPct(row) = current.train.cyanPct;
        uniformTestPct(row) = current.test.blackPct;
        projectiveTestPct(row) = current.test.greenPct;
        idealTestPct(row) = current.test.cyanPct;
        row = row + 1;
    end
end

summaryTable = table(model, method, rValue, accuracyTraining, accuracyTest, ...
    relativeRKHSError, maxPointwiseErrorTrain, maxPointwiseErrorTest, ...
    uniformTrainPct, projectiveTrainPct, idealTrainPct, ...
    uniformTestPct, projectiveTestPct, idealTestPct, ...
    'VariableNames', {'Model', 'Method', 'r', 'AccuracyTraining', ...
    'AccuracyTest', 'RelativeRKHSError', 'MaxPointwiseErrorTrain', ...
    'MaxPointwiseErrorTest', 'UniformTrainPct', 'ProjectiveTrainPct', ...
    'IdealTrainPct', 'UniformTestPct', 'ProjectiveTestPct', ...
    'IdealTestPct'});
end

%% ------------------------------------------------------------------------
function paperTable = createPaperLongTable(entries)
nRows = 2 * (1 + 2 * numel(entries));
data = strings(nRows, 1);
model = strings(nRows, 1);
method = strings(nRows, 1);
rValue = NaN(nRows, 1);
accuracy = NaN(nRows, 1);
pointwiseError = NaN(nRows, 1);
relativeRKHSError = NaN(nRows, 1);
uniformApplicabilityPct = NaN(nRows, 1);
projectiveApplicabilityPct = NaN(nRows, 1);
idealPointwiseApplicabilityPct = NaN(nRows, 1);

row = 1;
splitNames = {'train', 'test'};
dataLabels = ["Training", "Test"];

for splitIdx = 1:2
    splitName = splitNames{splitIdx};
    dataLabel = dataLabels(splitIdx);

    data(row) = dataLabel;
    model(row) = "G";
    method(row) = "FOM";
    accuracy(row) = entries{1}.fom.(splitName).accuracyFOM;
    pointwiseError(row) = 0;
    relativeRKHSError(row) = 0;
    row = row + 1;

    for idx = 1:numel(entries)
        entry = entries{idx};

        data(row) = dataLabel;
        model(row) = "G_" + string(entry.r) + "_direct";
        method(row) = "Direct";
        rValue(row) = entry.r;
        accuracy(row) = entry.direct.(splitName).accuracyROM;
        pointwiseError(row) = entry.direct.(splitName).maxPointwiseError;
        relativeRKHSError(row) = entry.direct.relativeRKHSError;
        uniformApplicabilityPct(row) = entry.direct.(splitName).blackPct;
        projectiveApplicabilityPct(row) = entry.direct.(splitName).greenPct;
        idealPointwiseApplicabilityPct(row) = entry.direct.(splitName).cyanPct;
        row = row + 1;

        data(row) = dataLabel;
        model(row) = "G_" + string(entry.r) + "_projection";
        method(row) = "Projection";
        rValue(row) = entry.r;
        accuracy(row) = entry.projection.(splitName).accuracyROM;
        pointwiseError(row) = entry.projection.(splitName).maxPointwiseError;
        relativeRKHSError(row) = entry.projection.relativeRKHSError;
        uniformApplicabilityPct(row) = entry.projection.(splitName).blackPct;
        projectiveApplicabilityPct(row) = entry.projection.(splitName).greenPct;
        idealPointwiseApplicabilityPct(row) = entry.projection.(splitName).cyanPct;
        row = row + 1;
    end
end

paperTable = table(data, model, method, rValue, accuracy, pointwiseError, ...
    relativeRKHSError, uniformApplicabilityPct, projectiveApplicabilityPct, ...
    idealPointwiseApplicabilityPct, 'VariableNames', ...
    {'Data', 'Model', 'Method', 'r', 'Accuracy', 'PointwiseError', ...
    'RelativeRKHSError', 'UniformApplicabilityPct', ...
    'ProjectiveApplicabilityPct', 'IdealPointwiseApplicabilityPct'});
end

%% ------------------------------------------------------------------------
function costTable = createModelCostTable(fom, rValues)
model = ["G"; "G_r_direct"; "G_r_projection"];
storedQuantities = ["2n+1"; "2r+1"; "2r+1"];
modelKernelEvaluations = ["n"; "r"; "r"];
greenFactorCost = ["not applicable"; ...
    "O(r) kernel evaluations + O(r^2) arithmetic"; ...
    "O(r) kernel evaluations + O(r^2) arithmetic"];
notes = ["n = " + string(numel(fom.coeffs)); ...
    "r in " + string(mat2str(rValues)); ...
    "r in " + string(mat2str(rValues))];

costTable = table(model, storedQuantities, modelKernelEvaluations, ...
    greenFactorCost, notes, 'VariableNames', {'Model', ...
    'StoredQuantities', 'ModelKernelEvaluations', 'GreenFactorCost', 'Notes'});
end

%% ------------------------------------------------------------------------
function saveIndividualFigure(figureDir, figureVisible, figureResolution, ...
    entry, methodKey, splitName, saveFigures)

fig = createIndividualFigure(figureVisible, entry, methodKey, splitName);
if saveFigures
    fileStem = sprintf('svm_%s_certificate_%s_r%d', ...
        methodKey, splitName, entry.r);
    saveFigurePair(fig, figureDir, fileStem, figureResolution);
end
end

%% ------------------------------------------------------------------------
function fig = createIndividualFigure(figureVisible, entry, methodKey, splitName)
method = entry.(methodKey);
split = method.(splitName);
methodTitle = methodDisplayName(methodKey);

fig = figure( ...
    'Name', sprintf('%s certificate - %s - r%d', ...
    methodTitle, splitName, entry.r), ...
    'Color', 'w', ...
    'Visible', figureVisible, ...
    'Position', [100 100 1300 720]);
ax = axes(fig);
hideAxesToolbar(ax);
titleText = certificateTitle(methodTitle, splitName, entry.r, split);
plotCertificate(ax, split, method.rkhsError, titleText, true);
end

%% ------------------------------------------------------------------------
function fig = createCombinedFigure(figureVisible, entries, methodKey)
numOrders = numel(entries);
methodTitle = methodDisplayName(methodKey);

fig = figure( ...
    'Name', sprintf('%s certificate comparison - train and test', methodTitle), ...
    'Color', 'w', ...
    'Visible', figureVisible, ...
    'Position', [40 40 1800 max(720, 350 * numOrders)]);

layout = tiledlayout(fig, numOrders, 2, ...
    'TileSpacing', 'compact', 'Padding', 'compact');
axesList = gobjects(2 * numOrders, 1);
legendHandles = gobjects(0);

for idx = 1:numOrders
    entry = entries{idx};
    method = entry.(methodKey);

    for splitIdx = 1:2
        if splitIdx == 1
            splitName = 'train';
        else
            splitName = 'test';
        end

        split = method.(splitName);
        axIdx = 2 * (idx - 1) + splitIdx;
        axesList(axIdx) = nexttile(layout);
        hideAxesToolbar(axesList(axIdx));
        titleText = certificateTitle(methodTitle, splitName, entry.r, split);
        [currentHandles, ~] = plotCertificate( ...
            axesList(axIdx), split, method.rkhsError, titleText, false);

        if isempty(legendHandles)
            legendHandles = currentHandles;
        end
    end
end

linkaxes(axesList, 'x');
title(layout, sprintf('%s certificates: train (left), test (right)', ...
    methodTitle), 'FontWeight', 'bold');

legendHandle = legend(axesList(1), legendHandles, certificateLegendLabels(), ...
    'Interpreter', 'latex', 'NumColumns', 4, 'Location', 'southoutside');
try
    legendHandle.Layout.Tile = 'south';
catch
    % Older MATLAB versions do not support tiled legend placement.
end
end

%% ------------------------------------------------------------------------
function name = methodDisplayName(methodKey)
if strcmp(methodKey, 'direct')
    name = 'Direct ROM';
elseif strcmp(methodKey, 'projection')
    name = 'Projected GMT ROM';
else
    error('Unknown method key: %s', methodKey);
end
end

%% ------------------------------------------------------------------------
function titleText = certificateTitle(methodTitle, splitName, r, split)
titleText = sprintf([ ...
    '%s | %s set | r = %d\n' ...
    'uniform = %.2f%% | projective = %.2f%% | ideal = %.2f%%'], ...
    methodTitle, upper(splitName), r, ...
    split.blackPct, split.greenPct, split.cyanPct);
end

%% ------------------------------------------------------------------------
function [legendHandles, yMax] = plotCertificate( ...
    ax, split, rkhsError, titleText, showLegend)

x = abs(split.z(:));
[x, order] = sort(x);
decisionROM = split.decisionROM(order);
decisionFOM = split.decisionFOM(order);
greenBound = split.greenBound(order);
absDecisionROM = abs(decisionROM);
pointwiseDecisionError = abs(decisionFOM - decisionROM);
blackMask = absDecisionROM > rkhsError;
greenMask = absDecisionROM > greenBound;
belowGreenMask = ~greenMask;
greenOnlyMask = greenMask & ~blackMask;
mismatchMask = sign(decisionROM) ~= sign(decisionFOM);

hold(ax, 'on');
hBelowGreen = plotLegendPoints(ax, x(belowGreenMask), ...
    absDecisionROM(belowGreenMask), ...
    'ro', 'MarkerSize', 4, 'MarkerFaceColor', 'r');
hGreenOnly = plotLegendPoints(ax, x(greenOnlyMask), ...
    absDecisionROM(greenOnlyMask), ...
    'bs', 'MarkerSize', 4, 'MarkerFaceColor', 'b');
hBlack = plotLegendPoints(ax, x(blackMask), absDecisionROM(blackMask), ...
    'mo', 'MarkerSize', 4, 'MarkerFaceColor', 'm');
hMismatch = plotLegendPoints(ax, x(mismatchMask), ...
    absDecisionROM(mismatchMask), ...
    'kx', 'MarkerSize', 7, 'LineWidth', 1.4);

hBlackBound = plot(ax, x, rkhsError * ones(size(x)), ...
    'Color', [0 0 0], 'LineStyle', '-', 'LineWidth', 2);
hGreenBound = plot(ax, x, greenBound, ...
    'Color', [0 0.5 0], 'LineStyle', '-', 'LineWidth', 2);
hCyanBound = plot(ax, x, pointwiseDecisionError, ...
    'Color', [0 0.7 0.8], 'LineStyle', '--', 'LineWidth', 2);

xlabel(ax, '$|z|$', 'Interpreter', 'latex', 'FontSize', 13);
ylabel(ax, '$|D_r(z)|$', 'Interpreter', 'latex', 'FontSize', 13);
title(ax, titleText, 'Interpreter', 'none', 'FontWeight', 'bold');
grid(ax, 'on');
box(ax, 'on');

legendHandles = [hBlackBound, hGreenBound, hCyanBound, hBelowGreen, ...
    hGreenOnly, hBlack, hMismatch];
if showLegend
    legend(ax, legendHandles, certificateLegendLabels(), ...
        'Interpreter', 'latex', 'Location', 'bestoutside', ...
        'NumColumns', 1);
end

allY = [absDecisionROM; pointwiseDecisionError; greenBound; rkhsError];
yMax = max(allY, [], 'omitnan');
if isempty(yMax) || ~isfinite(yMax) || yMax <= 0
    yMax = 1;
end
ylim(ax, [0, 1.05 * yMax]);
hold(ax, 'off');
end

%% ------------------------------------------------------------------------
function hideAxesToolbar(ax)
try
    ax.Toolbar.Visible = 'off';
catch
    % Axes toolbar visibility is unavailable in older MATLAB releases.
end
end

%% ------------------------------------------------------------------------
function handle = plotLegendPoints(ax, x, y, lineSpec, varargin)
if isempty(x)
    handle = plot(ax, NaN, NaN, lineSpec, varargin{:});
else
    handle = plot(ax, x, y, lineSpec, varargin{:});
end
end

%% ------------------------------------------------------------------------
function labels = certificateLegendLabels()
labels = { ...
    '$E_{\xi,\Omega}$ (uniform bound)', ...
    '$E_{\xi,\Omega}F_r(z)$ (projective bound)', ...
    '$|D(z)-D_r(z)|$ (ideal pointwise reference)', ...
    '$|D_r(z)| \leq E_{\xi,\Omega}F_r(z)$', ...
    '$E_{\xi,\Omega}F_r(z) < |D_r(z)| \leq E_{\xi,\Omega}$', ...
    '$|D_r(z)| > E_{\xi,\Omega}$', ...
    '$\mathrm{sign}(D_r) \neq \mathrm{sign}(D)$'};
end

%% ------------------------------------------------------------------------
function saveFigurePair(fig, figureDir, fileStem, resolution)
pngFile = fullfile(figureDir, [fileStem, '.png']);
figFile = fullfile(figureDir, [fileStem, '.fig']);
exportgraphics(fig, pngFile, 'Resolution', resolution);
savefig(fig, figFile);
end
