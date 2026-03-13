% CorrosionPixelClassifier - Production-grade MLP for pixel-wise corrosion classification
% 
% This MATLAB script trains a feedforward neural network to classify pixels into
% 5 corrosion classes based on color features (L, a, b, H, S, V, delta).
%
% Usage:
%   train_model('path/to/data.csv', 'output_dir')

function train_model(data_path, output_dir)
    %% Configuration
    config = load_config();
    
    % Set random seed for reproducibility
    rng(config.seed);
    
    % Create output directory with timestamp
    if nargin < 2 || isempty(output_dir)
        timestamp = datestr(now, 'yyyymmdd_HHMMSS');
        output_dir = fullfile('runs', timestamp);
    end
    mkdir(output_dir);
    mkdir(fullfile(output_dir, 'models'));
    mkdir(fullfile(output_dir, 'logs'));
    mkdir(fullfile(output_dir, 'reports'));
    
    fprintf('=== Corrosion Pixel Classifier Training ===\n');
    fprintf('Output directory: %s\n', output_dir);
    
    %% Load and preprocess data
    fprintf('Loading data from %s...\n', data_path);
    data = load_training_data(data_path);
    
    % Extract features and labels
    X = data.features;  % [N x 7]
    y = data.labels;    % [N x 1]
    class_names = data.class_names;
    num_classes = length(class_names);
    
    fprintf('Dataset size: %d samples\n', size(X, 1));
    fprintf('Features: %d dimensions\n', size(X, 2));
    fprintf('Classes: %s\n', strjoin(class_names, ', '));
    
    %% Check class distribution
    class_counts = histcounts(y, 1:num_classes+1);
    fprintf('Class distribution:\n');
    for i = 1:num_classes
        fprintf('  %s: %d (%.2f%%)\n', class_names{i}, class_counts(i), ...
            100*class_counts(i)/sum(class_counts));
    end
    
    %% Stratified split
    fprintf('\nPerforming stratified split (train/val/test)...\n');
    [X_train, y_train, X_val, y_val, X_test, y_test] = stratified_split(...
        X, y, config.train_ratio, config.val_ratio, config.seed);
    
    fprintf('Train: %d, Val: %d, Test: %d\n', ...
        size(X_train, 1), size(X_val, 1), size(X_test, 1));
    
    %% Compute class weights for imbalance handling
    class_weights = compute_class_weights(y_train, num_classes);
    fprintf('Class weights: [%s]\n', num2str(class_weights', '%.3f '));
    
    %% Build and train the neural network
    fprintf('\nBuilding neural network...\n');
    net = build_network(config);
    
    % Prepare training options
    options = trainingOptions('adam', ...
        'MaxEpochs', config.max_epochs, ...
        'MiniBatchSize', config.batch_size, ...
        'InitialLearnRate', config.learning_rate, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', false, ...
        'Plots', 'training-progress', ...
        'ValidationData', {X_val', y_val'}, ...
        'ValidationFrequency', 30, ...
        'Patience', config.patience, ...
        'PatienceCriterion', 'validation-loss', ...
        'ExecutionEnvironment', 'cpu', ...
        'Weights', class_weights);
    
    fprintf('Training network...\n');
    tic;
    net = trainNetwork(X_train', y_train', options);
    training_time = toc;
    fprintf('Training completed in %.2f seconds\n', training_time);
    
    %% Evaluate on test set
    fprintf('\nEvaluating on test set...\n');
    [predictions, probabilities] = predict_class(net, X_test');
    accuracy = mean(predictions == y_test);
    fprintf('Test Accuracy: %.4f\n', accuracy);
    
    %% Generate detailed metrics
    metrics = compute_metrics(y_test, predictions, probabilities, class_names);
    
    % Save metrics report
    metrics_report = struct();
    metrics_report.accuracy = accuracy;
    metrics_report.macro_f1 = metrics.macro_f1;
    metrics_report.per_class = metrics.per_class;
    metrics_report.confusion_matrix = metrics.confusion_matrix;
    metrics_report.training_time = training_time;
    metrics_report.config = config;
    
    save_json(fullfile(output_dir, 'reports', 'metrics.json'), metrics_report);
    fprintf('Metrics saved to %s\n', fullfile(output_dir, 'reports', 'metrics.json'));
    
    %% Save confusion matrix visualization
    figure('Name', 'Confusion Matrix');
    plot_confusion_matrix(metrics.confusion_matrix, class_names);
    saveas(gcf, fullfile(output_dir, 'reports', 'confusion_matrix.png'));
    close(gcf);
    
    %% Export model
    fprintf('\nExporting model...\n');
    
    % Save MATLAB model
    save(fullfile(output_dir, 'models', 'model.mat'), 'net', 'config', 'class_names');
    fprintf('MATLAB model saved to %s\n', fullfile(output_dir, 'models', 'model.mat'));
    
    % Export to ONNX
    export_onnx_model(net, output_dir, config);
    
    fprintf('\n=== Training Complete ===\n');
    fprintf('All artifacts saved to: %s\n', output_dir);
end

%% Data Loading and Preprocessing

function data = load_training_data(data_path)
    % Determine file type and load accordingly
    [~, ext] = fileparts(data_path);
    
    switch lower(ext)
        case '.csv'
            table_data = readtable(data_path);
        case '.parquet'
            % Requires parquet support - fallback to CSV if not available
            try
                table_data = readtable(data_path, 'FileType', 'parquet');
            catch
                error('Parquet support not available. Please convert to CSV.');
            end
        otherwise
            error('Unsupported file format: %s', ext);
    end
    
    % Validate required columns
    required_cols = {'L', 'a', 'b', 'H', 'S', 'V', 'delta', 'label'};
    missing_cols = setdiff(required_cols, table_data.Properties.VariableNames);
    if ~isempty(missing_cols)
        error('Missing required columns: %s', strjoin(missing_cols, ', '));
    end
    
    % Extract features
    features = table_data{:, required_cols(1:7)};
    features = double(features);
    
    % Validate feature ranges and normalize to [0, 1]
    features = validate_and_normalize_features(features);
    
    % Extract and encode labels
    labels_raw = table_data.label;
    [labels, class_names] = encode_labels(labels_raw);
    
    data.features = features;
    data.labels = labels;
    data.class_names = class_names;
end

function normalized = validate_and_normalize_features(features)
    % Expected ranges for each feature
    % L: 0-100, a: -128 to 127, b: -128 to 127
    % H: 0-360, S: 0-100, V: 0-100, delta: 0-100 (or similar)
    
    ranges = [
        0, 100;      % L
        -128, 127;   % a
        -128, 127;   % b
        0, 360;      % H
        0, 100;      % S
        0, 100;      % V
        0, 100       % delta (assumed)
    ];
    
    normalized = zeros(size(features));
    
    for i = 1:size(features, 2)
        col_min = min(features(:, i));
        col_max = max(features(:, i));
        
        % Check if values are within expected range
        expected_min = ranges(i, 1);
        expected_max = ranges(i, 2);
        
        if col_min < expected_min - 0.01 || col_max > expected_max + 0.01
            warning('Feature %d has values outside expected range [%.2f, %.2f]. Got [%.2f, %.2f]', ...
                i, expected_min, expected_max, col_min, col_max);
        end
        
        % Normalize to [0, 1]
        if col_max > col_min
            normalized(:, i) = (features(:, i) - col_min) / (col_max - col_min);
        else
            normalized(:, i) = 0.5; % Constant feature
        end
    end
    
    % Convert to single precision for neural network
    normalized = single(normalized);
end

function [labels, class_names] = encode_labels(labels_raw)
    % Map string labels to numeric indices
    % Expected: 'H', 'C1', 'C2', 'C3', 'C4' or numeric 1-5
    
    if isnumeric(labels_raw)
        labels = double(labels_raw);
        class_names = {'H', 'C1', 'C2', 'C3', 'C4'};
    else
        % String labels
        unique_labels = unique(labels_raw);
        class_names = cellstr(unique_labels);
        
        % Ensure standard ordering
        standard_order = {'H', 'C1', 'C2', 'C3', 'C4'};
        ordered_names = {};
        for i = 1:length(standard_order)
            idx = find(strcmp(standard_order(i), class_names));
            if ~isempty(idx)
                ordered_names{end+1} = class_names{idx};
            end
        end
        
        if isempty(ordered_names)
            ordered_names = class_names;
        end
        class_names = ordered_names;
        
        labels = zeros(size(labels_raw));
        for i = 1:length(class_names)
            labels(strcmp(labels_raw, class_names{i})) = i;
        end
        labels = double(labels);
    end
end

%% Stratified Split

function [X_train, y_train, X_val, y_val, X_test, y_test] = stratified_split(X, y, train_ratio, val_ratio, seed)
    rng(seed);
    
    num_samples = size(X, 1);
    num_classes = max(y);
    
    train_idx = [];
    val_idx = [];
    test_idx = [];
    
    % Split each class separately
    for c = 1:num_classes
        class_idx = find(y == c);
        n = length(class_idx);
        
        % Shuffle class indices
        class_idx = class_idx(randperm(n));
        
        n_train = floor(n * train_ratio);
        n_val = floor(n * val_ratio);
        
        train_idx = [train_idx; class_idx(1:n_train)];
        val_idx = [val_idx; class_idx(n_train+1:n_train+n_val)];
        test_idx = [test_idx; class_idx(n_train+n_val+1:end)];
    end
    
    % Shuffle final indices
    train_idx = train_idx(randperm(length(train_idx)));
    val_idx = val_idx(randperm(length(val_idx)));
    test_idx = test_idx(randperm(length(test_idx)));
    
    X_train = X(train_idx, :);
    y_train = y(train_idx);
    X_val = X(val_idx, :);
    y_val = y(val_idx);
    X_test = X(test_idx, :);
    y_test = y(test_idx);
end

%% Class Weights

function weights = compute_class_weights(y, num_classes)
    % Compute inverse frequency weights for imbalanced classes
    class_counts = histcounts(y, 1:num_classes+1);
    total = sum(class_counts);
    
    weights = zeros(1, num_classes);
    for i = 1:num_classes
        if class_counts(i) > 0
            weights(i) = total / (num_classes * class_counts(i));
        else
            weights(i) = 1.0;
        end
    end
    
    % Normalize weights
    weights = weights / mean(weights);
end

%% Network Architecture

function net = build_network(config)
    % Build the pyramid/funnel architecture:
    % Input(7) -> Dense(64) + ReLU + Dropout -> Dense(32) + ReLU + Dropout -> 
    % Dense(16) + ReLU -> Dense(5) + Softmax
    
    layers = [
        featureInputLayer(7, 'Name', 'input')
        
        fullyConnectedLayer(64, 'Name', 'fc1', ...
            'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
        reluLayer('Name', 'relu1')
        dropoutLayer(0.15, 'Name', 'dropout1')
        
        fullyConnectedLayer(32, 'Name', 'fc2', ...
            'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
        reluLayer('Name', 'relu2')
        dropoutLayer(0.15, 'Name', 'dropout2')
        
        fullyConnectedLayer(16, 'Name', 'fc3', ...
            'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
        reluLayer('Name', 'relu3')
        
        fullyConnectedLayer(5, 'Name', 'fc4', ...
            'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'output')
    ];
    
    % Initialize network with random weights (will be trained)
    net = dlnetwork(layerGraph(layers));
end

%% Prediction

function [predictions, probabilities] = predict_class(net, X)
    % X should be [7 x N]
    if isa(net, 'dlnetwork')
        % For dlnetwork, need to use forward
        scores = forward(net, dlarray(single(X)', 'CB'));
        scores = extractdata(scores);
    else
        scores = predict(net, X);
    end
    
    % Apply softmax if not already applied
    probabilities = softmax(scores, 1)';
    
    [~, predictions] = max(probabilities, [], 2);
    predictions = predictions';
end

%% Metrics Computation

function metrics = compute_metrics(y_true, y_pred, probabilities, class_names)
    num_classes = length(class_names);
    
    % Accuracy
    accuracy = mean(y_true == y_pred);
    
    % Confusion matrix
    confusion_mat = confusionmat(y_true, y_pred);
    
    % Per-class metrics
    per_class = struct();
    f1_scores = zeros(1, num_classes);
    
    for i = 1:num_classes
        tp = sum(y_pred(y_true == i) == i);
        fp = sum(y_pred(y_true ~= i) == i);
        fn = sum(y_pred(y_true == i) ~= i);
        
        precision = tp / (tp + fp + eps);
        recall = tp / (tp + fn + eps);
        f1 = 2 * precision * recall / (precision + recall + eps);
        
        per_class.(class_names{i}) = struct(...
            'precision', precision, ...
            'recall', recall, ...
            'f1', f1, ...
            'support', sum(y_true == i));
        
        f1_scores(i) = f1;
    end
    
    metrics.macro_f1 = mean(f1_scores);
    metrics.per_class = per_class;
    metrics.confusion_matrix = confusion_mat;
end

%% ONNX Export

function export_onnx_model(net, output_dir, config)
    % Create a simple wrapper for ONNX export
    % ONNX requires fixed input dimensions for the batch axis during export
    
    model_dir = fullfile(output_dir, 'models');
    
    % For dlnetwork, we need to convert to SeriesNetwork first or use custom export
    if isa(net, 'dlnetwork')
        % Convert layer graph to trainNetwork-compatible format
        lgraph = net.LayerGraph;
        
        % Replace classification layer for pure inference
        lgraph = removeLayers(lgraph, 'output');
        lgraph = addLayers(lgraph, ...
            regressionLayer('Name', 'regression_output'));
        lgraph = connectLayers(lgraph, 'fc4', 'regression_output');
        
        % Create dummy input for tracing
        dummy_input = rand(7, 1, 'single');
        
        try
            % Try direct ONNX export (MATLAB R2021a+)
            exportONNXNetwork(lgraph, fullfile(model_dir, 'model.onnx'), ...
                'SampleInputs', {dummy_input});
            fprintf('ONNX model exported to %s\n', fullfile(model_dir, 'model.onnx'));
            
            % Create quantized version
            create_quantized_onnx(fullfile(model_dir, 'model.onnx'), ...
                fullfile(model_dir, 'model_quantized.onnx'));
            
        catch ME
            warning('ONNX export failed: %s', ME.message);
            warning('Creating Python-compatible model description...');
            
            % Save network architecture as JSON for Python recreation
            save_network_architecture(lgraph, fullfile(model_dir, 'architecture.json'));
        end
    else
        % Standard SeriesNetwork
        try
            exportONNXNetwork(net, fullfile(model_dir, 'model.onnx'));
            fprintf('ONNX model exported to %s\n', fullfile(model_dir, 'model.onnx'));
        catch ME
            warning('ONNX export failed: %s', ME.message);
        end
    end
end

function create_quantized_onnx(input_path, output_path)
    % Create a Python script for quantization
    script = sprintf([
        'import onnx\n'
        'from onnxruntime.quantization import quantize_dynamic, QuantType\n'
        'quantize_dynamic("%s", "%s", weight_type=QuantType.QUInt8)\n'
    ], input_path, output_path);
    
    script_path = [tempdir, '/quantize_model.py'];
    fid = fopen(script_path, 'w');
    fwrite(fid, script);
    fclose(fid);
    
    try
        system(['python ', script_path]);
        if exist(output_path, 'file')
            fprintf('Quantized ONNX model created: %s\n', output_path);
        end
    catch
        warning('Could not create quantized model. onnxruntime not available.');
    end
end

function save_network_architecture(lgraph, output_path)
    % Save architecture details for recreation in Python
    layers_info = {};
    for i = 1:length(lgraph.Layers)
        layer = lgraph.Layers(i);
        layers_info{i} = struct(...
            'name', layer.Name, ...
            'type', class(layer), ...
            'details', struct2cell(layer));
    end
    
    arch = struct('layers', layers_info);
    save_json(output_path, arch);
end

%% Utilities

function save_json(path, data)
    % Simple JSON saver using native MATLAB functions
    fid = fopen(path, 'w');
    json_str = struct_to_json(data);
    fwrite(fid, json_str);
    fclose(fid);
end

function json_str = struct_to_json(s, indent_level)
    if nargin < 2
        indent_level = 0;
    end
    
    indent = repmat('  ', 1, indent_level);
    next_indent = repmat('  ', 1, indent_level + 1);
    
    if isstruct(s)
        fields = fieldnames(s);
        pairs = {};
        for i = 1:length(fields)
            key = fields{i};
            value = s.(key);
            value_str = struct_to_json(value, indent_level + 1);
            pairs{end+1} = sprintf('%s"%s": %s', next_indent, key, value_str);
        end
        json_str = ['{', newline, strjoin(pairs, [',', newline]), newline, indent, '}'];
    elseif iscell(s)
        items = {};
        for i = 1:length(s)
            items{end+1} = [next_indent, struct_to_json(s{i}, indent_level + 1)];
        end
        json_str = ['[', newline, strjoin(items, [',', newline]), newline, indent, ']'];
    elseif ischar(s) || isstring(s)
        json_str = ['"', char(s), '"'];
    elseif islogical(s)
        json_str = lower(char(string(s)));
    elseif isnumeric(s)
        if isscalar(s)
            if isnan(s) || isinf(s)
                json_str = 'null';
            else
                json_str = num2str(s);
            end
        else
            arr_str = arrayfun(@(x) struct_to_json(x, indent_level), s, ...
                'UniformOutput', false);
            json_str = ['[', strjoin(arr_str, ', '), ']'];
        end
    else
        json_str = 'null';
    end
end

function plot_confusion_matrix(cm, class_names)
    % Plot confusion matrix heatmap
    figure;
    imagesc(cm);
    colormap(gca, 'gray');
    colorbar;
    
    xlabel('Predicted Class');
    ylabel('True Class');
    title('Confusion Matrix');
    
    xticks(1:length(class_names));
    yticks(1:length(class_names));
    xticklabels(class_names);
    yticklabels(class_names);
    
    % Add text annotations
    for i = 1:size(cm, 1)
        for j = 1:size(cm, 2)
            text(j, i, num2str(cm(i, j)), ...
                'HorizontalAlignment', 'center', ...
                'VerticalAlignment', 'bottom', ...
                'Color', 'white');
        end
    end
end

function config = load_config()
    % Default configuration
    config.seed = 42;
    config.train_ratio = 0.7;
    config.val_ratio = 0.15;
    config.test_ratio = 0.15;
    config.max_epochs = 100;
    config.batch_size = 64;
    config.learning_rate = 0.001;
    config.patience = 10;
    config.hidden_layers = [64, 32, 16];
    config.dropout_rate = 0.15;
end
