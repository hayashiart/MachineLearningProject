import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:leaf_scan/app.dart';
import 'package:leaf_scan/blocs/health_cubit.dart';
import 'package:leaf_scan/blocs/history_cubit.dart';
import 'package:leaf_scan/blocs/settings_cubit.dart';
import 'package:leaf_scan/models/health_info.dart';
import 'package:leaf_scan/models/prediction.dart';
import 'package:leaf_scan/screens/result_screen.dart';
import 'package:leaf_scan/screens/tab_state.dart';
import 'package:leaf_scan/screens/uncertain_screen.dart';
import 'package:leaf_scan/services/api_service.dart';
import 'package:leaf_scan/services/history_service.dart';
import 'package:leaf_scan/services/settings_service.dart';
import 'package:leaf_scan/theme/app_theme.dart';
import 'package:leaf_scan/widgets/app_toggle.dart';
import 'package:leaf_scan/widgets/bottom_nav.dart';

class FakeApi implements ApiService {
  FakeApi({this.online = true});
  bool online;
  int healthCalls = 0;

  @override
  Future<HealthInfo> checkHealth() async {
    healthCalls++;
    if (!online) throw const ServerUnreachable();
    return const HealthInfo(
      status: 'ok',
      model: 'efficientnet_b0',
      device: 'mps',
      classes: 38,
      threshold: 0.6,
    );
  }

  @override
  Future<Prediction> predict(File image) async => sample;
}

final sample = Prediction.fromJson({
  'label': 'Tomato___Late_blight',
  'crop': 'Tomato',
  'disease': 'Late blight',
  'healthy': false,
  'confidence': 0.97,
  'uncertain': false,
  'top3': [
    {'label': 'Tomato___Late_blight', 'confidence': 0.97},
    {'label': 'Tomato___Early_blight', 'confidence': 0.02},
    {'label': 'Potato___Late_blight', 'confidence': 0.01},
  ],
  'description': 'A water mould that spreads in cool wet weather.',
  'advice': ['Remove affected leaves.', 'Avoid overhead watering.'],
  'heatmap': null,
  'inference_ms': 40.0,
});

final uncertainSample = Prediction.fromJson({
  'label': 'Tomato___Early_blight',
  'confidence': 0.41,
  'uncertain': true,
  'top3': [
    {'label': 'Tomato___Early_blight', 'confidence': 0.41},
  ],
  'advice': <dynamic>[],
  'heatmap': null,
  'inference_ms': 30,
});

ScanRecord record(int id, String label, double conf, DateTime date) =>
    ScanRecord(
      id: id,
      photoPath: '',
      label: label,
      crop: splitLabel(label).crop,
      disease: splitLabel(label).disease,
      confidence: conf,
      healthy: splitLabel(label).healthy,
      date: date,
    );

void _phone(WidgetTester tester) {
  tester.view.physicalSize = const Size(390, 844);
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
}

Future<void> _pumpApp(
  WidgetTester tester, {
  FakeApi? api,
  HistoryService? history,
}) async {
  _phone(tester);
  await tester.pumpWidget(
    LeafScanApp(
      settingsService: InMemorySettingsService(),
      apiService: api ?? FakeApi(),
      historyService: history ?? InMemoryHistoryService(),
    ),
  );
  await tester.pumpAndSettle();
}

/// A pushed screen with the app's cubits around it.
Future<void> _pumpScreen(
  WidgetTester tester,
  Widget screen, {
  HistoryService? history,
}) async {
  _phone(tester);
  final settings = InMemorySettingsService();
  final api = FakeApi();
  await tester.pumpWidget(
    MultiBlocProvider(
      providers: [
        BlocProvider(
          create: (_) => SettingsCubit(settings: settings, api: api)..load(),
        ),
        BlocProvider(create: (_) => HealthCubit(api)),
        BlocProvider(
          create: (_) =>
              HistoryCubit(history ?? InMemoryHistoryService())..load(),
        ),
      ],
      child: MaterialApp(theme: AppTheme.light, home: screen),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  setUp(() => currentTab.value = AppTab.scan);

  testWidgets('Home shows server status and hides Last scan when empty', (
    tester,
  ) async {
    await _pumpApp(tester);
    expect(find.text('Is this leaf healthy?'), findsOneWidget);
    expect(find.text('Server connected'), findsOneWidget);
    expect(find.text('Last scan'.toUpperCase()), findsNothing);
  });

  testWidgets('Home shows offline chip and newest scan', (tester) async {
    final now = DateTime.now();
    final history = InMemoryHistoryService([
      record(
        1,
        'Tomato___Late_blight',
        0.97,
        now.subtract(const Duration(hours: 1)),
      ),
      record(
        2,
        'Potato___healthy',
        0.99,
        now.subtract(const Duration(days: 3)),
      ),
    ]);
    await _pumpApp(tester, api: FakeApi(online: false), history: history);
    expect(find.text('Server offline'), findsOneWidget);
    expect(find.text('LAST SCAN'), findsOneWidget);
    expect(find.text('Late blight'), findsOneWidget);
  });

  testWidgets('History filters and opens a saved result', (tester) async {
    final now = DateTime.now();
    final history = InMemoryHistoryService([
      record(1, 'Tomato___Late_blight', 0.97, now),
      record(
        2,
        'Potato___healthy',
        0.99,
        now.subtract(const Duration(days: 3)),
      ),
    ]);
    await _pumpApp(tester, history: history);
    currentTab.value = AppTab.history;
    await tester.pumpAndSettle();
    expect(find.text('2 scans'), findsOneWidget);
    expect(find.text('TODAY'), findsOneWidget);
    expect(find.text('EARLIER'), findsOneWidget);

    final healthyChip = find.widgetWithText(InkWell, 'Healthy').first;
    await tester.ensureVisible(healthyChip);
    await tester.tap(healthyChip);
    await tester.pumpAndSettle();
    expect(find.text('Late blight'), findsNothing);
    expect(find.text('2 scans'), findsOneWidget);

    final allChip = find.widgetWithText(InkWell, 'All').first;
    await tester.ensureVisible(allChip);
    await tester.tap(allChip);
    await tester.pumpAndSettle();
    await tester.tap(find.text('Late blight'));
    await tester.pumpAndSettle();
    expect(find.text('Disease detected'), findsOneWidget);
    expect(find.text('OTHER POSSIBILITIES'), findsNothing); // read-only mode
  });

  testWidgets('Settings persists toggles and tests the connection', (
    tester,
  ) async {
    await _pumpApp(tester);
    currentTab.value = AppTab.settings;
    await tester.pumpAndSettle();
    expect(find.text('http://localhost:8000'), findsOneWidget);

    await tester.tap(find.text('Test connection'));
    await tester.pumpAndSettle();
    expect(find.text('Connected'), findsOneWidget);
    expect(find.text('efficientnet_b0 · mps'), findsOneWidget);

    final element = tester.element(find.text('Settings').first);
    final cubit = BlocProvider.of<SettingsCubit>(element);
    expect(cubit.state.showHeatmap, isTrue);
    await tester.tap(find.byType(AppToggle).first);
    await tester.pumpAndSettle();
    expect(cubit.state.showHeatmap, isFalse);
  });

  testWidgets('Live Result binds the prediction and saves once', (
    tester,
  ) async {
    final history = InMemoryHistoryService();
    await _pumpScreen(
      tester,
      Builder(
        builder: (context) => Scaffold(
          body: Center(
            child: TextButton(
              onPressed: () =>
                  Navigator.of(context)
                      .push(ResultScreen.liveRoute(sample, '')),
              child: const Text('open'),
            ),
          ),
        ),
      ),
      history: history,
    );
    await tester.tap(find.text('open'));
    await tester.pumpAndSettle();
    expect(find.text('Disease detected'), findsOneWidget);
    expect(find.text('Tomato'), findsOneWidget);
    expect(find.text('Late blight'), findsOneWidget);
    expect(find.text('97%'), findsNWidgets(2));
    expect(find.text('Tomato · Early blight'), findsOneWidget);
    expect(find.text('Remove affected leaves.'), findsOneWidget);
    expect(find.text('Heatmap'), findsNothing); // no heatmap in the response
    expect(find.textContaining('Saved to'), findsOneWidget);
    expect(await history.list(), hasLength(1));
  });

  testWidgets('Uncertain uses the closest match', (tester) async {
    await _pumpScreen(
      tester,
      UncertainScreen(prediction: uncertainSample, photoPath: ''),
    );
    expect(find.text('Not sure'), findsOneWidget);
    expect(find.textContaining('Tomato · Early blight at'), findsOneWidget);
    expect(find.textContaining('41%'), findsOneWidget);
  });
}
