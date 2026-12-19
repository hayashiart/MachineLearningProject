import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// Persisted user settings.
class AppSettings {
  const AppSettings({
    required this.baseUrl,
    required this.showHeatmap,
    required this.saveHistory,
  });

  final String baseUrl;
  final bool showHeatmap;
  final bool saveHistory;

  AppSettings copyWith({
    String? baseUrl,
    bool? showHeatmap,
    bool? saveHistory,
  }) => AppSettings(
    baseUrl: baseUrl ?? this.baseUrl,
    showHeatmap: showHeatmap ?? this.showHeatmap,
    saveHistory: saveHistory ?? this.saveHistory,
  );
}

abstract class SettingsService {
  Future<AppSettings> load();
  Future<void> setBaseUrl(String url);
  Future<void> setShowHeatmap(bool value);
  Future<void> setSaveHistory(bool value);

  /// `http://localhost:8000` on iOS, `http://10.0.2.2:8000` on Android.
  static String get defaultBaseUrl {
    if (!kIsWeb && Platform.isAndroid) return 'http://10.0.2.2:8000';
    return 'http://localhost:8000';
  }
}

class SharedPrefsSettingsService implements SettingsService {
  static const _kBaseUrl = 'baseUrl';
  static const _kShowHeatmap = 'showHeatmap';
  static const _kSaveHistory = 'saveHistory';

  Future<SharedPreferences> get _prefs => SharedPreferences.getInstance();

  @override
  Future<AppSettings> load() async {
    final p = await _prefs;
    return AppSettings(
      baseUrl: p.getString(_kBaseUrl) ?? SettingsService.defaultBaseUrl,
      showHeatmap: p.getBool(_kShowHeatmap) ?? true,
      saveHistory: p.getBool(_kSaveHistory) ?? true,
    );
  }

  @override
  Future<void> setBaseUrl(String url) async =>
      (await _prefs).setString(_kBaseUrl, url);

  @override
  Future<void> setShowHeatmap(bool value) async =>
      (await _prefs).setBool(_kShowHeatmap, value);

  @override
  Future<void> setSaveHistory(bool value) async =>
      (await _prefs).setBool(_kSaveHistory, value);
}

/// In-memory settings for tests.
class InMemorySettingsService implements SettingsService {
  InMemorySettingsService([AppSettings? initial])
    : _settings =
          initial ??
          AppSettings(
            baseUrl: SettingsService.defaultBaseUrl,
            showHeatmap: true,
            saveHistory: true,
          );

  AppSettings _settings;

  @override
  Future<AppSettings> load() async => _settings;

  @override
  Future<void> setBaseUrl(String url) async =>
      _settings = _settings.copyWith(baseUrl: url);

  @override
  Future<void> setShowHeatmap(bool value) async =>
      _settings = _settings.copyWith(showHeatmap: value);

  @override
  Future<void> setSaveHistory(bool value) async =>
      _settings = _settings.copyWith(saveHistory: value);
}
