%% Лабораторна робота №10, варіант 8. Дідик Богдан, КНШІ-32
% Класифікація зображень: Keyboard, Microphone, DualSense (замість Webcam)
% Мережі: модифікована VGG-19 та власна згорткова мережа
clear; close all; clc;
rng(8);                                    % фіксуємо випадковість (варіант 8)
path = fullfile(pwd, 'My_Pict');           % каталог з підкаталогами класів

%% 1. Структура VGG-19 (transfer learning)
vgg = vgg19;                               % попередньо навчена мережа (ImageNet)
layers_VGG = vgg.Layers;
numClasses = 3;
iFC  = find(strcmp({layers_VGG.Name}, 'fc8'));     % останній повнозв'язний шар
iOut = find(strcmp({layers_VGG.Name}, 'output'));  % шар класифікації
layers_VGG(iFC)  = fullyConnectedLayer(numClasses, 'Name', 'fc8_new');
layers_VGG(iOut) = classificationLayer('Name', 'output_new');
fprintf('VGG-19: %d шарів, замінено шари %d і %d\n', numel(layers_VGG), iFC, iOut);

%% 2. Власна структура DLNN
layers_my = [
    imageInputLayer([227 227 3], 'Name', 'input')
    convolution2dLayer(5, 16, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv3')
    batchNormalizationLayer('Name', 'bn3')
    reluLayer('Name', 'relu3')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool3')
    fullyConnectedLayer(numClasses, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')];

%% 3. Підготовка даних
imageSize_VGG = layers_VGG(1).InputSize(1:2);      % 224x224
imageSize_my  = layers_my(1).InputSize(1:2);       % 227x227
imds = imageDatastore(path, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');
disp(countEachLabel(imds));
% один поділ для обох мереж: 18 навчальних і 32 тестових зображення на клас
[TrainingImages, TestImages] = splitEachLabel(imds, 18, 'randomize');
TrainingImages_VGG = copy(TrainingImages); TestImages_VGG = copy(TestImages);
TrainingImages_my  = copy(TrainingImages); TestImages_my  = copy(TestImages);
% зміна роздільної здатності під вхідний шар кожної мережі
TrainingImages_VGG.ReadFcn = @(p) imresize(imread(p), imageSize_VGG);
TestImages_VGG.ReadFcn     = @(p) imresize(imread(p), imageSize_VGG);
TrainingImages_my.ReadFcn  = @(p) imresize(imread(p), imageSize_my);
TestImages_my.ReadFcn      = @(p) imresize(imread(p), imageSize_my);
disp(countEachLabel(TrainingImages)); disp(countEachLabel(TestImages));

% приклад зображення кожної категорії
figure('Name', 'Приклади');
cats = categories(imds.Labels);
for k = 1:numel(cats)
    subplot(1, numel(cats), k);
    imshow(readimage(imds, find(imds.Labels == cats{k}, 1)));
    title(cats{k});
end

%% 4. Навчання
opts = trainingOptions('sgdm', 'InitialLearnRate', 0.001, 'MaxEpochs', 10, ...
    'MiniBatchSize', 5, 'Shuffle', 'every-epoch', 'Verbose', true, ...
    'Plots', 'none');
% для VGG-19 менший крок: з 0.001 loss став NaN на 14-й ітерації
opts_VGG = trainingOptions('sgdm', 'InitialLearnRate', 1e-4, 'MaxEpochs', 10, ...
    'MiniBatchSize', 5, 'Shuffle', 'every-epoch', 'Verbose', true, ...
    'Plots', 'none');
tic; [Net_VGG, info_VGG] = trainNetwork(TrainingImages_VGG, layers_VGG, opts_VGG); t_VGG = toc;
tic; [Net_my, info_my] = trainNetwork(TrainingImages_my,  layers_my,  opts); t_my  = toc;

%% 5. Оцінка якості
predictedLabels_VGG = classify(Net_VGG, TestImages_VGG);
accuracy_VGG = mean(predictedLabels_VGG == TestImages_VGG.Labels)
predictedLabels_my = classify(Net_my, TestImages_my);
accuracy_my = mean(predictedLabels_my == TestImages_my.Labels)
fprintf('Час навчання: VGG-19 %.1f c, власна мережа %.1f c\n', t_VGG, t_my);

figure('Name', 'Confusion');
tiledlayout(1,2); nexttile; confusionchart(TestImages_VGG.Labels, predictedLabels_VGG);
title(sprintf('VGG-19, accuracy = %.2f%%', 100*accuracy_VGG));
nexttile; confusionchart(TestImages_my.Labels, predictedLabels_my);
title(sprintf('Власна мережа, accuracy = %.2f%%', 100*accuracy_my));

% графіки ходу навчання (дані trainNetwork: точність і втрати на кожній ітерації)
figure('Name', 'Training', 'Position', [50 50 900 600]);
tiledlayout(2,1);
nexttile; plot(info_VGG.TrainingAccuracy, '-'); hold on; plot(info_my.TrainingAccuracy, '-');
ylabel('Accuracy, %'); legend('VGG-19', 'Власна мережа', 'Location', 'southeast'); grid on; title('Точність на mini-batch');
nexttile; plot(info_VGG.TrainingLoss, '-'); hold on; plot(info_my.TrainingLoss, '-');
ylabel('Loss'); xlabel('Ітерація'); legend('VGG-19', 'Власна мережа'); grid on; title('Функція втрат');
