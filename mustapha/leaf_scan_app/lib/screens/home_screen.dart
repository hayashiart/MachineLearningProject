import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:image_picker/image_picker.dart';

import '../blocs/health_cubit.dart';
import '../blocs/history_cubit.dart';
import '../blocs/settings_cubit.dart';
import '../models/scan_time.dart';
import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../theme/app_theme.dart';
import '../widgets/app_card.dart';
import '../widgets/app_icons.dart';
import '../widgets/buttons.dart';
import '../widgets/numbered_tips.dart';
import '../widgets/scan_row.dart';
import '../widgets/status_chip.dart';
import 'analysing_screen.dart';
import 'camera_screen.dart';
import 'result_screen.dart';

const _homeTips = [
  'One leaf, filling the frame',
  'Daylight, no flash or hard shadow',
  'A plain background behind it',
];

/// Home (tab: Scan). Matches design/Main.dc.html.
class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> with WidgetsBindingObserver {
  final _picker = ImagePicker();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    context.read<HealthCubit>().check();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      context.read<HealthCubit>().check();
    }
  }

  Future<void> _pickFromGallery() async {
    final picked = await _picker.pickImage(source: ImageSource.gallery);
    if (picked == null || !mounted) return;
    await Navigator.of(context).push(AnalysingScreen.route(File(picked.path)));
  }

  @override
  Widget build(BuildContext context) {
    return BlocListener<SettingsCubit, SettingsState>(
      // A new server address is worth a fresh health check.
      listenWhen: (a, b) => a.loaded && a.baseUrl != b.baseUrl,
      listener: (context, _) => context.read<HealthCubit>().check(),
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(
          AppSpace.screenSide,
          AppSpace.screenTopTab,
          AppSpace.screenSide,
          20,
        ),
        child: Gapped(
          gap: AppSpace.sectionGapLarge,
          children: [
            // Header: logo + name, server chip.
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Flexible(
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const AppIconWidget(
                        AppIcon.leaf,
                        size: 28,
                        color: AppColors.primary,
                      ),
                      const SizedBox(width: 8),
                      Flexible(
                        child: Text(
                          'LeafScan',
                          style: AppText.appName,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 12),
                BlocBuilder<HealthCubit, HealthState>(
                  builder: (context, health) => switch (health.status) {
                    HealthStatus.connected => const ServerChip(
                      label: 'Server connected',
                      online: true,
                    ),
                    HealthStatus.offline => const ServerChip(
                      label: 'Server offline',
                      online: false,
                    ),
                    HealthStatus.checking when health.info == null =>
                      const ServerChip(label: 'Checking server', online: false),
                    HealthStatus.checking => const ServerChip(
                      label: 'Server connected',
                      online: true,
                    ),
                    HealthStatus.unknown => const ServerChip(
                      label: 'Checking server',
                      online: false,
                    ),
                  },
                ),
              ],
            ),
            // Headline.
            Gapped(
              gap: 10,
              children: [
                Text('Is this leaf healthy?', style: AppText.homeHeadline),
                Text(
                  'Photograph one leaf. LeafScan names the disease and tells you what to do next.',
                  style: AppText.body16,
                ),
              ],
            ),
            // Actions.
            Gapped(
              gap: 12,
              children: [
                PrimaryButton(
                  label: 'Scan a leaf',
                  icon: AppIcon.camera,
                  height: 64,
                  fontSize: 17,
                  iconSize: 24,
                  onPressed: () =>
                      Navigator.of(context).push(CameraScreen.route()),
                ),
                OutlineButton(
                  label: 'Choose from gallery',
                  icon: AppIcon.image,
                  height: 64,
                  fontSize: 17,
                  iconSize: 24,
                  onPressed: _pickFromGallery,
                ),
              ],
            ),
            // Tips card.
            const AppCard(
              child: Gapped(
                gap: AppSpace.cardGap,
                children: [
                  SectionLabel('For a clear result'),
                  NumberedTips(tips: _homeTips),
                ],
              ),
            ),
            // Last scan (hidden when history is empty).
            BlocBuilder<HistoryCubit, HistoryState>(
              buildWhen: (a, b) => a.latest?.id != b.latest?.id,
              builder: (context, history) {
                final last = history.latest;
                if (last == null) return const SizedBox.shrink();
                return Gapped(
                  gap: 8,
                  children: [
                    const SectionLabel('Last scan'),
                    ScanRow(
                      record: last,
                      subtitle: '${last.crop} · ${formatScanTime(last.date)}',
                      compact: true,
                      onTap: () =>
                          Navigator.of(context)
                              .push(ResultScreen.savedRoute(last)),
                    ),
                  ],
                );
              },
            ),
          ],
        ),
      ),
    );
  }
}
