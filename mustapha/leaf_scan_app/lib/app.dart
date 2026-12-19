import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import 'blocs/health_cubit.dart';
import 'blocs/history_cubit.dart';
import 'blocs/settings_cubit.dart';
import 'screens/root_shell.dart';
import 'services/api_service.dart';
import 'services/history_service.dart';
import 'services/settings_service.dart';
import 'theme/app_theme.dart';

/// Root widget. Services are injected so tests can pass in-memory fakes.
class LeafScanApp extends StatelessWidget {
  const LeafScanApp({
    super.key,
    required this.settingsService,
    required this.apiService,
    required this.historyService,
  });

  final SettingsService settingsService;
  final ApiService apiService;
  final HistoryService historyService;

  @override
  Widget build(BuildContext context) {
    return MultiRepositoryProvider(
      providers: [
        RepositoryProvider<SettingsService>.value(value: settingsService),
        RepositoryProvider<ApiService>.value(value: apiService),
        RepositoryProvider<HistoryService>.value(value: historyService),
      ],
      child: MultiBlocProvider(
        providers: [
          BlocProvider(
            create: (_) =>
                SettingsCubit(settings: settingsService, api: apiService)
                  ..load(),
          ),
          BlocProvider(create: (_) => HealthCubit(apiService)),
          BlocProvider(create: (_) => HistoryCubit(historyService)..load()),
        ],
        child: MaterialApp(
          title: 'LeafScan',
          debugShowCheckedModeBanner: false,
          theme: AppTheme.light,
          home: const RootShell(),
        ),
      ),
    );
  }
}
