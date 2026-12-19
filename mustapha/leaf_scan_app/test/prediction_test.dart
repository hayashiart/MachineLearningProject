import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:leaf_scan/models/prediction.dart';

void main() {
  const sample = '''
  {
    "label": "Tomato___Late_blight",
    "crop": "Tomato",
    "disease": "Late blight",
    "healthy": false,
    "confidence": 0.97,
    "uncertain": false,
    "top3": [
      {"label": "Tomato___Late_blight", "confidence": 0.97},
      {"label": "Tomato___Early_blight", "confidence": 0.02},
      {"label": "Potato___Late_blight", "confidence": 0.01}
    ],
    "description": "A water mould.",
    "advice": ["Remove affected leaves.", "Avoid overhead watering."],
    "heatmap": "iVBORw0KGgo=",
    "inference_ms": 40.0
  }''';

  test('Prediction.fromJson reads every field', () {
    final p = Prediction.fromJson(jsonDecode(sample) as Map<String, dynamic>);
    expect(p.label, 'Tomato___Late_blight');
    expect(p.crop, 'Tomato');
    expect(p.disease, 'Late blight');
    expect(p.healthy, isFalse);
    expect(p.confidence, 0.97);
    expect(p.uncertain, isFalse);
    expect(p.top3, hasLength(3));
    expect(p.top3[1].displayLabel, 'Tomato · Early blight');
    expect(p.top3[2].crop, 'Potato');
    expect(p.description, 'A water mould.');
    expect(p.advice, hasLength(2));
    expect(p.hasHeatmap, isTrue);
    expect(p.heatmapBytes, isNotNull);
    expect(p.inferenceMs, 40.0);
    expect(p.percent, '97%');
  });

  test('null heatmap and integer confidence are tolerated', () {
    final p = Prediction.fromJson({
      'label': 'Potato___healthy',
      'confidence': 1,
      'top3': <dynamic>[],
      'advice': <dynamic>[],
      'heatmap': null,
      'inference_ms': 12,
    });
    expect(p.crop, 'Potato');
    expect(p.disease, 'healthy');
    expect(p.healthy, isTrue);
    expect(p.confidence, 1.0);
    expect(p.hasHeatmap, isFalse);
    expect(p.heatmapBytes, isNull);
  });

  test('splitLabel matches the server', () {
    expect(splitLabel('Tomato___Late_blight'), (
      crop: 'Tomato',
      disease: 'Late blight',
      healthy: false,
    ));
    expect(splitLabel('Pepper,_bell___healthy').healthy, isTrue);
    expect(splitLabel('Corn_(maize)').disease, 'Unknown');
  });

  test('ScanRecord round-trips through a database map', () {
    final p = Prediction.fromJson(jsonDecode(sample) as Map<String, dynamic>);
    final r = ScanRecord.fromPrediction(
      p,
      photoPath: '/docs/scans/1.jpg',
      date: DateTime(2026, 11, 7, 10, 42),
    );
    final back = ScanRecord.fromMap({...r.toMap(), 'id': 7});
    expect(back.id, 7);
    expect(back.photoPath, '/docs/scans/1.jpg');
    expect(back.label, 'Tomato___Late_blight');
    expect(back.crop, 'Tomato');
    expect(back.disease, 'Late blight');
    expect(back.confidence, 0.97);
    expect(back.healthy, isFalse);
    expect(back.date, DateTime(2026, 11, 7, 10, 42));
  });
}
