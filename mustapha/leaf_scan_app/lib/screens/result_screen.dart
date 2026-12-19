import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../blocs/history_cubit.dart';
import '../blocs/result_cubit.dart';
import '../blocs/settings_cubit.dart';
import '../models/prediction.dart';
import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../theme/app_theme.dart';
import '../widgets/app_card.dart';
import '../widgets/app_icons.dart';
import '../widgets/bottom_nav.dart';
import '../widgets/buttons.dart';
import '../widgets/confidence_bar.dart';
import '../widgets/numbered_tips.dart';
import '../widgets/pushed_header.dart';
import '../widgets/scan_photo.dart';
import '../widgets/status_chip.dart';
import 'app_navigation.dart';
import 'camera_screen.dart';

/// Result (scrolls). Matches design/Result.dc.html.
///
/// Opened live after a scan with [liveRoute], or read-only from a saved
/// [ScanRecord] with [savedRoute] (no heatmap, no server call).
class ResultScreen extends StatelessWidget {
  const ResultScreen._({required this._view});

  final _ResultView _view;

  static Route<void> liveRoute(Prediction prediction, String photoPath) =>
      MaterialPageRoute<void>(
        settings: const RouteSettings(name: RouteNames.result),
        builder: (context) {
          final settings = context.read<SettingsCubit>().state;
          return BlocProvider(
            create: (context) => ResultCubit(
              prediction: prediction,
              photoPath: photoPath,
              showHeatmapByDefault: settings.showHeatmap,
              saveToHistory: settings.saveHistory,
              history: context.read<HistoryCubit>(),
            )..saveOnce(),
            child: ResultScreen._(
              view: _ResultView.live(
                prediction,
                photoPath,
                settings.saveHistory,
              ),
            ),
          );
        },
      );

  static Route<void> savedRoute(ScanRecord record) => MaterialPageRoute<void>(
    settings: const RouteSettings(name: RouteNames.result),
    builder: (_) => ResultScreen._(view: _ResultView.saved(record)),
  );

  @override
  Widget build(BuildContext context) {
    final v = _view;
    return Scaffold(
      backgroundColor: AppColors.background,
      body: Column(
        children: [
          PushedHeader(
            title: 'Result',
            leadingIcon: AppIcon.chevronLeft,
            leadingLabel: 'Back',
            onLeading: () => Navigator.of(context).pop(),
          ),
          Expanded(
            child: SingleChildScrollView(
              padding: const EdgeInsets.fromLTRB(
                AppSpace.screenSide,
                4,
                AppSpace.screenSide,
                24,
              ),
              child: Gapped(
                gap: AppSpace.sectionGap,
                children: [
                  // Photo + heatmap toggle.
                  if (v.prediction case final p? when p.hasHeatmap)
                    _PhotoWithHeatmap(prediction: p, photoPath: v.photoPath)
                  else
                    ScanPhoto(path: v.photoPath, height: 250),
                  // Status, crop, disease, confidence.
                  Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      StatusChip(status: v.status),
                      const SizedBox(height: 10),
                      Text(
                        v.crop,
                        style: AppText.sans(
                          size: 15,
                          weight: FontWeight.w500,
                          color: AppColors.textSecondary,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(v.diseaseTitle, style: AppText.resultTitle),
                      const SizedBox(height: 10),
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.baseline,
                        textBaseline: TextBaseline.alphabetic,
                        children: [
                          Text(
                            v.percent,
                            style: AppText.mono(
                              size: 28,
                              color: v.healthy
                                  ? AppColors.primary
                                  : AppColors.warningNumber,
                            ),
                          ),
                          const SizedBox(width: 8),
                          Text(
                            'confidence',
                            style: AppText.sans(
                              size: 15,
                              color: AppColors.textSecondary,
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                  // Other possibilities (live only).
                  if (v.prediction case final p? when p.top3.isNotEmpty)
                    AppCard(
                      child: Gapped(
                        gap: AppSpace.cardGap,
                        children: [
                          const SectionLabel('Other possibilities'),
                          Gapped(
                            gap: 12,
                            children: [
                              for (var i = 0; i < p.top3.length; i++)
                                ConfidenceBar(
                                  label: p.top3[i].displayTitle,
                                  value: p.top3[i].confidence,
                                  highlight: i == 0,
                                  highlightColor: p.healthy
                                      ? AppColors.primary
                                      : AppColors.warning,
                                ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  // What to do (live only).
                  if (v.prediction case final p?
                      when p.description.isNotEmpty || p.advice.isNotEmpty)
                    AppCard(
                      child: Gapped(
                        gap: AppSpace.cardGap,
                        children: [
                          const SectionLabel('What to do'),
                          if (p.description.isNotEmpty)
                            Text(p.description, style: AppText.body15Secondary),
                          if (p.advice.isNotEmpty)
                            NumberedTips(tips: p.advice, lineHeight: 1.45),
                        ],
                      ),
                    ),
                  if (v.prediction == null)
                    Text(
                      'Details are only kept for the scan itself. Scan the leaf again for advice.',
                      style: AppText.caption13,
                    ),
                  // Actions.
                  Gapped(
                    gap: 10,
                    children: [
                      PrimaryButton(
                        label: 'Scan another leaf',
                        icon: AppIcon.camera,
                        onPressed: () =>
                            returnToCamera(context, CameraScreen.route),
                      ),
                      Center(child: _SavedLine(view: v)),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// What the screen shows, from either a live prediction or a saved record.
class _ResultView {
  _ResultView.live(Prediction p, this.photoPath, this.savesToHistory)
    : prediction = p,
      record = null,
      crop = p.crop,
      diseaseTitle = p.diseaseTitle,
      percent = p.percent,
      healthy = p.healthy,
      status = p.status;

  _ResultView.saved(ScanRecord r)
    : prediction = null,
      record = r,
      photoPath = r.photoPath,
      savesToHistory = true,
      crop = r.crop,
      diseaseTitle = r.diseaseTitle,
      percent = r.percent,
      healthy = r.healthy,
      status = r.status;

  final Prediction? prediction;
  final ScanRecord? record;
  final String photoPath;
  final bool savesToHistory;
  final String crop;
  final String diseaseTitle;
  final String percent;
  final bool healthy;
  final ScanStatus status;
}

class _PhotoWithHeatmap extends StatelessWidget {
  const _PhotoWithHeatmap({required this.prediction, required this.photoPath});

  final Prediction prediction;
  final String photoPath;

  @override
  Widget build(BuildContext context) {
    return BlocBuilder<ResultCubit, ResultState>(
      buildWhen: (a, b) => a.showHeatmap != b.showHeatmap,
      builder: (context, state) => Gapped(
        gap: 10,
        children: [
          ScanPhoto(
            path: photoPath,
            height: 250,
            heatmap: prediction.heatmapBytes,
            showHeatmap: state.showHeatmap,
          ),
          Row(
            children: [
              Expanded(
                child: Text(
                  'Warm areas show where the model looked.',
                  style: AppText.sans(
                    size: 13,
                    lineHeight: 1.35,
                    color: AppColors.textSecondary,
                  ),
                ),
              ),
              const SizedBox(width: 12),
              _ViewToggle(
                heat: state.showHeatmap,
                onChanged: context.read<ResultCubit>().setShowHeatmap,
              ),
            ],
          ),
        ],
      ),
    );
  }
}

/// "Saved to History" line with the save status for live results.
class _SavedLine extends StatelessWidget {
  const _SavedLine({required this.view});

  final _ResultView view;

  @override
  Widget build(BuildContext context) {
    final secondary = AppText.sans(size: 14, color: AppColors.textSecondary);
    final link = WidgetSpan(
      alignment: PlaceholderAlignment.baseline,
      baseline: TextBaseline.alphabetic,
      child: GestureDetector(
        onTap: () => showTab(context, AppTab.history),
        child: Text(
          'History',
          style: AppText.sans(
            size: 14,
            weight: FontWeight.w600,
            color: AppColors.primary,
          ),
        ),
      ),
    );
    if (view.prediction == null) {
      return Text.rich(
        TextSpan(text: 'Saved to ', style: secondary, children: [link]),
      );
    }
    if (!view.savesToHistory) {
      return Text('Not saved: history is off in Settings.', style: secondary);
    }
    return BlocBuilder<ResultCubit, ResultState>(
      buildWhen: (a, b) =>
          a.saving != b.saving ||
          a.saved != b.saved ||
          a.saveError != b.saveError,
      builder: (context, state) {
        if (state.saveError != null) {
          return Text(
            state.saveError!,
            textAlign: TextAlign.center,
            style: secondary.copyWith(color: AppColors.warningText),
          );
        }
        if (state.saving) return Text('Saving to History', style: secondary);
        return Text.rich(
          TextSpan(text: 'Saved to ', style: secondary, children: [link]),
        );
      },
    );
  }
}

/// Photo / Heatmap segmented pill.
class _ViewToggle extends StatelessWidget {
  const _ViewToggle({required this.heat, required this.onChanged});

  final bool heat;
  final ValueChanged<bool> onChanged;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(4),
      decoration: BoxDecoration(
        color: AppColors.surface,
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: AppColors.border),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          _Segment(
            label: 'Photo',
            selected: !heat,
            onTap: () => onChanged(false),
          ),
          const SizedBox(width: 4),
          _Segment(
            label: 'Heatmap',
            selected: heat,
            onTap: () => onChanged(true),
          ),
        ],
      ),
    );
  }
}

class _Segment extends StatelessWidget {
  const _Segment({
    required this.label,
    required this.selected,
    required this.onTap,
  });

  final String label;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      selected: selected,
      child: Material(
        color: selected ? AppColors.text : Colors.transparent,
        borderRadius: BorderRadius.circular(999),
        clipBehavior: Clip.antiAlias,
        child: InkWell(
          onTap: onTap,
          child: Container(
            height: 44,
            padding: const EdgeInsets.symmetric(horizontal: 14),
            alignment: Alignment.center,
            child: Text(
              label,
              style: AppText.sans(
                size: 14,
                weight: FontWeight.w600,
                color: selected ? Colors.white : AppColors.text,
              ),
            ),
          ),
        ),
      ),
    );
  }
}
