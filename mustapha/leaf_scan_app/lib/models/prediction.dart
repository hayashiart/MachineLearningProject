import 'dart:convert';
import 'dart:typed_data';

/// One entry of the `top3` list in the `/predict` response.
class TopPrediction {
  const TopPrediction({required this.label, required this.confidence});

  factory TopPrediction.fromJson(Map<String, dynamic> json) => TopPrediction(
    label: json['label'] as String? ?? '',
    confidence: _toDouble(json['confidence']),
  );

  /// Raw class name from the model, e.g. `Tomato___Late_blight`.
  final String label;

  /// 0..1
  final double confidence;

  String get crop => splitLabel(label).crop;
  String get disease => splitLabel(label).disease;
  bool get healthy => splitLabel(label).healthy;

  /// `Tomato · Late blight`, as shown on the Result and Uncertain screens.
  String get displayLabel => '$crop · $disease';

  String get percent => formatPercent(confidence);

  Map<String, dynamic> toJson() => {'label': label, 'confidence': confidence};
}

/// The `/predict` response.
class Prediction {
  const Prediction({
    required this.label,
    required this.crop,
    required this.disease,
    required this.healthy,
    required this.confidence,
    required this.uncertain,
    required this.top3,
    required this.description,
    required this.advice,
    required this.heatmapBase64,
    required this.inferenceMs,
  });

  factory Prediction.fromJson(Map<String, dynamic> json) {
    final label = json['label'] as String? ?? '';
    final parts = splitLabel(label);
    return Prediction(
      label: label,
      crop: json['crop'] as String? ?? parts.crop,
      disease: json['disease'] as String? ?? parts.disease,
      healthy: json['healthy'] as bool? ?? parts.healthy,
      confidence: _toDouble(json['confidence']),
      uncertain: json['uncertain'] as bool? ?? false,
      top3: [
        for (final item in (json['top3'] as List<dynamic>? ?? const []))
          TopPrediction.fromJson(item as Map<String, dynamic>),
      ],
      description: json['description'] as String? ?? '',
      advice: [
        for (final step in (json['advice'] as List<dynamic>? ?? const []))
          step.toString(),
      ],
      heatmapBase64: json['heatmap'] as String?,
      inferenceMs: _toDouble(json['inference_ms']),
    );
  }

  /// Raw class name, e.g. `Tomato___Late_blight`.
  final String label;
  final String crop;
  final String disease;
  final bool healthy;

  /// 0..1
  final double confidence;

  /// True when confidence is below the server's threshold.
  final bool uncertain;
  final List<TopPrediction> top3;
  final String description;
  final List<String> advice;

  /// Base64 PNG of the Grad-CAM overlay, or null when the server was asked
  /// not to produce one.
  final String? heatmapBase64;
  final double inferenceMs;

  String get percent => formatPercent(confidence);

  bool get hasHeatmap => heatmapBase64 != null && heatmapBase64!.isNotEmpty;

  /// Decoded heatmap PNG bytes, or null when there is no heatmap or the
  /// base64 is malformed.
  Uint8List? get heatmapBytes {
    final data = heatmapBase64;
    if (data == null || data.isEmpty) return null;
    try {
      return base64Decode(base64.normalize(data));
    } on FormatException {
      return null;
    }
  }

  Map<String, dynamic> toJson() => {
    'label': label,
    'crop': crop,
    'disease': disease,
    'healthy': healthy,
    'confidence': confidence,
    'uncertain': uncertain,
    'top3': [for (final t in top3) t.toJson()],
    'description': description,
    'advice': advice,
    'heatmap': heatmapBase64,
    'inference_ms': inferenceMs,
  };
}

/// A scan saved to History.
class ScanRecord {
  const ScanRecord({
    this.id,
    required this.photoPath,
    required this.label,
    required this.crop,
    required this.disease,
    required this.confidence,
    required this.healthy,
    required this.date,
  });

  factory ScanRecord.fromPrediction(
    Prediction prediction, {
    required String photoPath,
    DateTime? date,
  }) => ScanRecord(
    photoPath: photoPath,
    label: prediction.label,
    crop: prediction.crop,
    disease: prediction.disease,
    confidence: prediction.confidence,
    healthy: prediction.healthy,
    date: date ?? DateTime.now(),
  );

  /// Row shape used by the history database.
  factory ScanRecord.fromMap(Map<String, dynamic> map) => ScanRecord(
    id: map['id'] as int?,
    photoPath: map['photo_path'] as String? ?? '',
    label: map['label'] as String? ?? '',
    crop: map['crop'] as String? ?? '',
    disease: map['disease'] as String? ?? '',
    confidence: _toDouble(map['confidence']),
    healthy: (map['healthy'] as int? ?? 0) == 1,
    date: DateTime.fromMillisecondsSinceEpoch(map['date'] as int? ?? 0),
  );

  /// Null until the record has been inserted into the database.
  final int? id;

  /// Absolute path of the copy of the photo in the app documents folder.
  final String photoPath;
  final String label;
  final String crop;
  final String disease;

  /// 0..1
  final double confidence;
  final bool healthy;
  final DateTime date;

  String get percent => formatPercent(confidence);

  Map<String, dynamic> toMap() => {
    if (id != null) 'id': id,
    'photo_path': photoPath,
    'label': label,
    'crop': crop,
    'disease': disease,
    'confidence': confidence,
    'healthy': healthy ? 1 : 0,
    'date': date.millisecondsSinceEpoch,
  };

  ScanRecord copyWith({int? id}) => ScanRecord(
    id: id ?? this.id,
    photoPath: photoPath,
    label: label,
    crop: crop,
    disease: disease,
    confidence: confidence,
    healthy: healthy,
    date: date,
  );
}

/// Parts of a raw class label, split the same way as the server's
/// `split_label`: `Tomato___Late_blight` -> (Tomato, Late blight, false).
typedef LabelParts = ({String crop, String disease, bool healthy});

LabelParts splitLabel(String label) {
  final i = label.indexOf('___');
  final rawCrop = i < 0 ? label : label.substring(0, i);
  final rawDisease = i < 0 ? '' : label.substring(i + 3);
  final crop = rawCrop.replaceAll('_', ' ').trim();
  var disease = rawDisease.replaceAll('_', ' ').trim();
  if (disease.isEmpty) disease = 'Unknown';
  return (
    crop: crop,
    disease: disease,
    healthy: disease.toLowerCase() == 'healthy',
  );
}

/// `0.973` -> `97%`.
String formatPercent(double confidence) => '${(confidence * 100).round()}%';

double _toDouble(Object? value) => switch (value) {
  num n => n.toDouble(),
  String s => double.tryParse(s) ?? 0,
  _ => 0,
};

/// Visual status used by chips and rows. Never shown by colour alone.
enum ScanStatus { diseased, healthy, uncertain }

extension PredictionStatus on Prediction {
  ScanStatus get status => uncertain
      ? ScanStatus.uncertain
      : healthy
      ? ScanStatus.healthy
      : ScanStatus.diseased;
}

extension ScanRecordStatus on ScanRecord {
  ScanStatus get status => healthy ? ScanStatus.healthy : ScanStatus.diseased;
}

/// `healthy` -> `Healthy`; other names are already capitalised by the server.
String titleCase(String s) =>
    s.isEmpty ? s : s[0].toUpperCase() + s.substring(1);

extension PredictionTitles on Prediction {
  String get diseaseTitle => titleCase(disease);
}

extension ScanRecordTitles on ScanRecord {
  String get diseaseTitle => titleCase(disease);
}

extension TopPredictionTitles on TopPrediction {
  String get diseaseTitle => titleCase(disease);
  String get displayTitle => '$crop · $diseaseTitle';
}
