import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'app.dart';
import 'services/api_service.dart';
import 'services/history_service.dart';
import 'services/settings_service.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  SystemChrome.setSystemUIOverlayStyle(
    const SystemUiOverlayStyle(
      statusBarColor: Colors.transparent,
      statusBarIconBrightness: Brightness.dark,
      statusBarBrightness: Brightness.light,
    ),
  );
  final settings = SharedPrefsSettingsService();
  runApp(
    LeafScanApp(
      settingsService: settings,
      apiService: HttpApiService(settings: settings),
      historyService: SqfliteHistoryService(),
    ),
  );
}
