import 'package:equatable/equatable.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../models/health_info.dart';
import '../services/api_service.dart';
import '../services/settings_service.dart';

enum TestStatus { idle, testing, success, failure }

class SettingsState extends Equatable {
  const SettingsState({
    this.loaded = false,
    this.baseUrl = '',
    this.showHeatmap = true,
    this.saveHistory = true,
    this.testStatus = TestStatus.idle,
    this.testInfo,
    this.testError,
  });

  final bool loaded;
  final String baseUrl;
  final bool showHeatmap;
  final bool saveHistory;
  final TestStatus testStatus;
  final HealthInfo? testInfo;
  final String? testError;

  SettingsState copyWith({
    bool? loaded,
    String? baseUrl,
    bool? showHeatmap,
    bool? saveHistory,
    TestStatus? testStatus,
    HealthInfo? testInfo,
    String? testError,
    bool clearTest = false,
  }) => SettingsState(
    loaded: loaded ?? this.loaded,
    baseUrl: baseUrl ?? this.baseUrl,
    showHeatmap: showHeatmap ?? this.showHeatmap,
    saveHistory: saveHistory ?? this.saveHistory,
    testStatus: clearTest ? TestStatus.idle : (testStatus ?? this.testStatus),
    testInfo: clearTest ? null : (testInfo ?? this.testInfo),
    testError: clearTest ? null : (testError ?? this.testError),
  );

  @override
  List<Object?> get props => [
    loaded,
    baseUrl,
    showHeatmap,
    saveHistory,
    testStatus,
    testInfo?.summary,
    testError,
  ];
}

class SettingsCubit extends Cubit<SettingsState> {
  SettingsCubit({required this._settings, required this._api})
    : super(const SettingsState());

  final SettingsService _settings;
  final ApiService _api;

  Future<void> load() async {
    final s = await _settings.load();
    if (isClosed) return;
    emit(
      state.copyWith(
        loaded: true,
        baseUrl: s.baseUrl,
        showHeatmap: s.showHeatmap,
        saveHistory: s.saveHistory,
      ),
    );
  }

  Future<void> setBaseUrl(String url) async {
    final trimmed = url.trim();
    if (trimmed == state.baseUrl) return;
    emit(state.copyWith(baseUrl: trimmed, clearTest: true));
    await _settings.setBaseUrl(trimmed);
  }

  Future<void> setShowHeatmap(bool value) async {
    emit(state.copyWith(showHeatmap: value));
    await _settings.setShowHeatmap(value);
  }

  Future<void> setSaveHistory(bool value) async {
    emit(state.copyWith(saveHistory: value));
    await _settings.setSaveHistory(value);
  }

  Future<void> testConnection() async {
    emit(state.copyWith(testStatus: TestStatus.testing, clearTest: false));
    try {
      final info = await _api.checkHealth();
      if (isClosed) return;
      emit(state.copyWith(testStatus: TestStatus.success, testInfo: info));
    } on ApiException catch (e) {
      if (isClosed) return;
      emit(
        state.copyWith(testStatus: TestStatus.failure, testError: e.message),
      );
    }
  }
}
