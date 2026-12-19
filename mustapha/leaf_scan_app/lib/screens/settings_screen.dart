import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../blocs/health_cubit.dart';
import '../blocs/history_cubit.dart';
import '../blocs/settings_cubit.dart';
import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../theme/app_theme.dart';
import '../widgets/app_card.dart';
import '../widgets/app_icons.dart';
import '../widgets/app_toggle.dart';
import '../widgets/buttons.dart';

/// Settings (tab). Matches design/Settings.dc.html.
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  final _url = TextEditingController();

  @override
  void initState() {
    super.initState();
    _url.text = context.read<SettingsCubit>().state.baseUrl;
  }

  @override
  void dispose() {
    _url.dispose();
    super.dispose();
  }

  Future<void> _confirmClear() async {
    final yes = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        backgroundColor: AppColors.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(AppRadius.card),
        ),
        title: Text(
          'Clear history?',
          style: AppText.display(size: 24, lineHeight: 1.2),
        ),
        content: Text(
          'Every saved scan and its photo will be deleted. This cannot be undone.',
          style: AppText.body15Secondary,
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(false),
            child: Text(
              'Keep',
              style: AppText.button(15, color: AppColors.primaryDark),
            ),
          ),
          TextButton(
            onPressed: () => Navigator.of(context).pop(true),
            child: Text(
              'Clear',
              style: AppText.button(15, color: AppColors.warningText),
            ),
          ),
        ],
      ),
    );
    if (yes == true && mounted) await context.read<HistoryCubit>().clear();
  }

  @override
  Widget build(BuildContext context) {
    return BlocListener<SettingsCubit, SettingsState>(
      // Keep the field in sync when settings finish loading from disk.
      listenWhen: (a, b) => !a.loaded && b.loaded,
      listener: (context, state) {
        if (_url.text != state.baseUrl) _url.text = state.baseUrl;
      },
      child: LayoutBuilder(
        builder: (context, constraints) => SingleChildScrollView(
          child: ConstrainedBox(
            constraints: BoxConstraints(minHeight: constraints.maxHeight),
            child: IntrinsicHeight(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(
                  AppSpace.screenSide,
                  AppSpace.screenTopTab,
                  AppSpace.screenSide,
                  20,
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Text('Settings', style: AppText.screenTitle),
                    const SizedBox(height: AppSpace.sectionGap),
                    // Server card.
                    AppCard(
                      child: Gapped(
                        gap: 14,
                        children: [
                          const SectionLabel('Server'),
                          Gapped(
                            gap: 6,
                            children: [
                              Text('Server address', style: AppText.label15),
                              _UrlField(
                                controller: _url,
                                onChanged: context
                                    .read<SettingsCubit>()
                                    .setBaseUrl,
                                onSubmitted: (_) => context
                                    .read<SettingsCubit>()
                                    .testConnection(),
                              ),
                              Text(
                                'The address of the computer running the LeafScan server, on the same Wi-Fi.',
                                style: AppText.caption13,
                              ),
                            ],
                          ),
                          BlocBuilder<SettingsCubit, SettingsState>(
                            buildWhen: (a, b) => a.testStatus != b.testStatus,
                            builder: (context, state) => OutlineButton(
                              label: state.testStatus == TestStatus.testing
                                  ? 'Testing connection'
                                  : 'Test connection',
                              height: 52,
                              radius: AppRadius.settingsButton,
                              onPressed: state.testStatus == TestStatus.testing
                                  ? null
                                  : context
                                        .read<SettingsCubit>()
                                        .testConnection,
                            ),
                          ),
                          const _ConnectionBanner(),
                        ],
                      ),
                    ),
                    const SizedBox(height: AppSpace.sectionGap),
                    // Toggles card.
                    BlocBuilder<SettingsCubit, SettingsState>(
                      buildWhen: (a, b) =>
                          a.showHeatmap != b.showHeatmap ||
                          a.saveHistory != b.saveHistory,
                      builder: (context, state) => AppCard(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 18,
                          vertical: 6,
                        ),
                        child: Column(
                          children: [
                            _ToggleRow(
                              label: 'Show heatmap on results',
                              value: state.showHeatmap,
                              onChanged: context
                                  .read<SettingsCubit>()
                                  .setShowHeatmap,
                            ),
                            const Divider(
                              height: 1,
                              thickness: 1,
                              color: AppColors.divider,
                            ),
                            _ToggleRow(
                              label: 'Save scans to history',
                              value: state.saveHistory,
                              onChanged: context
                                  .read<SettingsCubit>()
                                  .setSaveHistory,
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: AppSpace.sectionGap),
                    BlocBuilder<HistoryCubit, HistoryState>(
                      buildWhen: (a, b) =>
                          a.clearing != b.clearing || a.total != b.total,
                      builder: (context, state) => OutlineButton(
                        label: state.clearing ? 'Clearing' : 'Clear history',
                        height: 52,
                        radius: AppRadius.settingsButton,
                        borderColor: AppColors.warning,
                        textColor: AppColors.warningText,
                        onPressed: state.clearing || state.total == 0
                            ? null
                            : _confirmClear,
                      ),
                    ),
                    const SizedBox(height: AppSpace.sectionGap),
                    const Spacer(),
                    Text(
                      'LeafScan · Deep Learning and Visual Intelligence course project',
                      textAlign: TextAlign.center,
                      style: AppText.sans(
                        size: 13,
                        lineHeight: 1.5,
                        color: AppColors.textSecondary,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// 52 tall, radius 12, 1.5 px border, background fill, mono 15/500.
class _UrlField extends StatelessWidget {
  const _UrlField({
    required this.controller,
    required this.onChanged,
    required this.onSubmitted,
  });

  final TextEditingController controller;
  final ValueChanged<String> onChanged;
  final ValueChanged<String> onSubmitted;

  @override
  Widget build(BuildContext context) {
    final border = OutlineInputBorder(
      borderRadius: BorderRadius.circular(AppRadius.input),
      borderSide: const BorderSide(color: AppColors.inputBorder, width: 1.5),
    );
    return SizedBox(
      height: 52,
      child: TextField(
        controller: controller,
        keyboardType: TextInputType.url,
        autocorrect: false,
        textInputAction: TextInputAction.done,
        onChanged: onChanged,
        onSubmitted: onSubmitted,
        style: AppText.mono(size: 15),
        cursorColor: AppColors.primary,
        decoration: InputDecoration(
          isDense: true,
          filled: true,
          fillColor: AppColors.background,
          contentPadding: const EdgeInsets.symmetric(horizontal: 14),
          border: border,
          enabledBorder: border,
          focusedBorder: border.copyWith(
            borderSide: const BorderSide(color: AppColors.primary, width: 1.5),
          ),
        ),
      ),
    );
  }
}

/// Connection banner: the Test result when there is one, otherwise the
/// Home health check.
class _ConnectionBanner extends StatelessWidget {
  const _ConnectionBanner();

  @override
  Widget build(BuildContext context) {
    return BlocBuilder<SettingsCubit, SettingsState>(
      buildWhen: (a, b) =>
          a.testStatus != b.testStatus ||
          a.testInfo?.summary != b.testInfo?.summary ||
          a.testError != b.testError,
      builder: (context, settings) {
        switch (settings.testStatus) {
          case TestStatus.testing:
            return const _Banner.neutral(
              title: 'Testing',
              detail: 'Calling /health',
            );
          case TestStatus.success:
            final info = settings.testInfo!;
            return _Banner.ok(
              title: 'Connected',
              detail: '${info.model} · ${info.device}',
            );
          case TestStatus.failure:
            return _Banner.bad(
              title: 'Not connected',
              detail: settings.testError ?? '',
            );
          case TestStatus.idle:
            return BlocBuilder<HealthCubit, HealthState>(
              builder: (context, health) => switch (health.status) {
                HealthStatus.connected => _Banner.ok(
                  title: 'Connected',
                  detail: health.info?.summary ?? '',
                ),
                HealthStatus.offline => _Banner.bad(
                  title: 'Not connected',
                  detail: health.error ?? '',
                ),
                _ => const SizedBox.shrink(),
              },
            );
        }
      },
    );
  }
}

class _Banner extends StatelessWidget {
  const _Banner.ok({required this.title, required this.detail})
    : bg = AppColors.primarySoft,
      fg = AppColors.primaryDark,
      icon = AppIcon.checkCircle;

  const _Banner.bad({required this.title, required this.detail})
    : bg = AppColors.warningSoft,
      fg = AppColors.warningText,
      icon = AppIcon.alertTriangle;

  const _Banner.neutral({required this.title, required this.detail})
    : bg = AppColors.neutralChip,
      fg = AppColors.neutralChipText,
      icon = AppIcon.helpCircle;

  final String title;
  final String detail;
  final Color bg;
  final Color fg;
  final AppIcon icon;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        children: [
          AppIconWidget(icon, size: 22, color: fg),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: AppText.sans(
                    size: 15,
                    weight: FontWeight.w600,
                    color: fg,
                  ),
                ),
                if (detail.isNotEmpty) ...[
                  const SizedBox(height: 2),
                  Text(detail, style: AppText.mono(size: 13, color: fg)),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _ToggleRow extends StatelessWidget {
  const _ToggleRow({
    required this.label,
    required this.value,
    required this.onChanged,
  });

  final String label;
  final bool value;
  final ValueChanged<bool> onChanged;

  @override
  Widget build(BuildContext context) {
    return ConstrainedBox(
      constraints: const BoxConstraints(minHeight: 60),
      child: Row(
        children: [
          Expanded(child: Text(label, style: AppText.sans(size: 16))),
          const SizedBox(width: 16),
          AppToggle(value: value, onChanged: onChanged, semanticLabel: label),
        ],
      ),
    );
  }
}
