import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:path_provider/path_provider.dart';
import 'package:video_player/video_player.dart';

import 'api_config.dart';

void main() => runApp(const HeadMotionApp());

class HeadMotionApp extends StatelessWidget {
  const HeadMotionApp({super.key});

  @override
  Widget build(BuildContext context) {
    const ink = Color(0xFF18232B);
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'HeadMotion',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFFE66C4C)),
        scaffoldBackgroundColor: const Color(0xFFF7F5F0),
        fontFamily: 'Georgia',
        useMaterial3: true,
        textTheme: const TextTheme(
          bodyMedium: TextStyle(fontFamily: 'Arial', color: ink),
          labelLarge: TextStyle(
            fontFamily: 'Arial',
            fontWeight: FontWeight.w700,
          ),
        ),
      ),
      home: const CreatorHome(),
    );
  }
}

class CreatorHome extends StatefulWidget {
  const CreatorHome({super.key});

  @override
  State<CreatorHome> createState() => _CreatorHomeState();
}

class _CreatorHomeState extends State<CreatorHome> {
  List<Uri> get _prepareUris => ApiConfig.prepareUris;

  List<Uri> get _apiUris => ApiConfig.apiUris;

  final ImagePicker _imagePicker = ImagePicker();
  bool _isGenerating = false;
  bool _isSourcePrepared = false;
  Uint8List? _sourceBytes;
  Uint8List? _resultBytes;
  String? _sourceName;
  String? _statusMessage;
  VideoPlayerController? _videoController;

  @override
  void initState() {
    super.initState();
    ApiConfig.loadSavedUrl();
  }

  final _actions = const [
    ('left', 'Left', Icons.arrow_back),
    ('right', 'Right', Icons.arrow_forward),
    ('up', 'Up', Icons.arrow_upward),
    ('down', 'Down', Icons.arrow_downward),
    ('smile', 'Smile', Icons.sentiment_satisfied_alt_outlined),
    ('blink', 'Blink', Icons.visibility_off_outlined),
  ];

  Future<void> _chooseSource() async {
    await showModalBottomSheet<void>(
      context: context,
      backgroundColor: const Color(0xFFF7F5F0),
      builder: (context) => SafeArea(
        child: Wrap(
          children: [
            ListTile(
              leading: const Icon(Icons.camera_alt_outlined),
              title: const Text('Take a photo'),
              onTap: () {
                Navigator.pop(context);
                _takePhoto();
              },
            ),
            ListTile(
              leading: const Icon(Icons.photo_library_outlined),
              title: const Text('Choose from gallery / files'),
              onTap: () {
                Navigator.pop(context);
                _pickFile();
              },
            ),
          ],
        ),
      ),
    );
  }

  Future<void> _takePhoto() async {
    if (Platform.isWindows || Platform.isLinux || Platform.isMacOS) {
      await _pickFile();
      return;
    }
    final photo = await _imagePicker.pickImage(
      source: ImageSource.camera,
      imageQuality: 80,
    );
    if (photo == null) return;
    final bytes = await photo.readAsBytes();
    setState(() {
      _sourceBytes = bytes;
      _sourceName = photo.name;
      _resultBytes = null;
      _isSourcePrepared = false;
    });
    unawaited(_prepareSource());
  }

  Future<void> _pickFile() async {
    final result = await FilePicker.platform.pickFiles(
      type: FileType.image,
      withData: true,
    );
    final file = result?.files.single;
    if (file?.bytes == null) return;
    setState(() {
      _sourceBytes = file!.bytes;
      _sourceName = file.name;
      _resultBytes = null;
      _isSourcePrepared = false;
    });
    unawaited(_prepareSource());
  }

  Future<http.StreamedResponse> _sendPrepareSource(Uri uri) async {
    final request = http.MultipartRequest('POST', uri)
      ..files.add(
        http.MultipartFile.fromBytes(
          'image',
          _sourceBytes!,
          filename: _sourceName ?? 'portrait.jpg',
        ),
      );
    return request.send();
  }

  Future<void> _prepareSource() async {
    if (_sourceBytes == null || _isSourcePrepared) return;

    for (final uri in _prepareUris) {
      try {
        debugPrint(
          '[HeadMotion API REQUEST] Preparing source... Hitting URL: $uri',
        );
        final response = await _sendPrepareSource(
          uri,
        ).timeout(const Duration(seconds: 180));
        final body = await response.stream.bytesToString();
        debugPrint(
          '[HeadMotion API RESPONSE] URL: $uri | Status: ${response.statusCode} | Response: $body',
        );
        if (response.statusCode == 200) {
          _isSourcePrepared = true;
          debugPrint('[HeadMotion] prepare-source succeeded: $uri');
          return;
        }
        debugPrint(
          '[HeadMotion] prepare-source failed $uri: ${response.statusCode} $body',
        );
      } catch (error, stackTrace) {
        debugPrint('[HeadMotion] prepare-source error $uri: $error');
        debugPrintStack(stackTrace: stackTrace);
      }
    }
  }

  @override
  void dispose() {
    _videoController?.dispose();
    super.dispose();
  }

  Future<http.Response> _sendAnimate(Uri uri, String action) async {
    final request = http.MultipartRequest('POST', uri)
      ..fields['action'] = action
      ..fields['intensity'] = '0.8'
      ..files.add(
        http.MultipartFile.fromBytes(
          'image',
          _sourceBytes!,
          filename: _sourceName ?? 'portrait.jpg',
        ),
      );
    final streamed = await request.send();
    return http.Response.fromStream(streamed);
  }

  String? _activeAction;

  Future<void> _animate(String actionKey) async {
    if (_sourceBytes == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('First add a portrait photo.')),
      );
      return;
    }

    final isReturn = _activeAction == actionKey;
    final actionToSend = isReturn ? '${actionKey}_return' : actionKey;

    final oldController = _videoController;

    if (mounted) {
      setState(() {
        _isGenerating = true;
        _resultBytes = _sourceBytes;
        _statusMessage = _isSourcePrepared
            ? 'Generating "$actionToSend"...'
            : 'Preparing source for "$actionToSend"...';
      });
    }

    try {
      if (!_isSourcePrepared) {
        await _prepareSource();
      }
      if (mounted) {
        setState(() {
          _statusMessage = 'Sending "$actionToSend" request...';
        });
      }

      http.Response? response;
      late Uint8List bytes;
      Uri? usedUri;
      for (final uri in _apiUris) {
        try {
          debugPrint(
            '[HeadMotion API REQUEST] Action: "$actionToSend" | Hitting URL: $uri',
          );
          final res = await _sendAnimate(
            uri,
            actionToSend,
          ).timeout(const Duration(seconds: 300));
          debugPrint(
            '[HeadMotion API RESPONSE] Action: "$actionToSend" | URL: $uri | Status Code: ${res.statusCode} | Bytes Length: ${res.bodyBytes.length}',
          );
          if (res.statusCode == 200) {
            response = res;
            bytes = res.bodyBytes;
            usedUri = uri;
            break;
          }
          debugPrint(
            '[HeadMotion API RESPONSE BODY] URL: $uri | Response Text: ${res.body}',
          );
        } catch (error, stackTrace) {
          debugPrint('[HeadMotion API ERROR] URL: $uri | Error: $error');
          debugPrintStack(stackTrace: stackTrace);
          continue;
        }
      }

      if (usedUri == null || response == null) {
        throw Exception('Server unreachable or request timed out');
      }

      final contentType = response.headers['content-type'] ?? '';
      if (contentType.contains('image/') ||
          usedUri.path.contains('animate-action-image')) {
        if (!mounted) return;
        setState(() {
          _resultBytes = bytes;
          _activeAction = isReturn ? null : actionKey;
          _statusMessage = 'Generated $actionToSend preview';
        });
      } else {
        final payload = jsonDecode(utf8.decode(bytes)) as Map<String, dynamic>;
        final videoBytes = base64Decode(payload['video_base64'] as String);
        final finalImageBytes = base64Decode(
          payload['final_image_base64'] as String,
        );

        final directory = await getTemporaryDirectory();
        final output = File('${directory.path}/headmotion_action.mp4');
        await output.writeAsBytes(videoBytes, flush: true);
        final controller = VideoPlayerController.file(output);
        await controller.initialize();
        await controller.setLooping(false);
        await controller.setPlaybackSpeed(0.85);
        await controller.seekTo(Duration.zero);

        if (isReturn) {
          controller.addListener(() {
            if (controller.value.position >= controller.value.duration) {
              if (mounted) {
                setState(() {
                  _videoController = null;
                  _resultBytes = _sourceBytes;
                });
              }
            }
          });
        }

        await controller.play();
        if (!mounted) return;

        setState(() {
          _videoController = controller;
          _resultBytes = _sourceBytes;
          _activeAction = isReturn ? null : actionKey;
          _statusMessage = isReturn
              ? 'Returned to center'
              : 'Loaded video for $actionKey';
        });

        Future.delayed(const Duration(milliseconds: 100), () {
          oldController?.dispose();
        });
      }
    } catch (error, stackTrace) {
      debugPrint('[HeadMotion] API error: $error');
      debugPrintStack(stackTrace: stackTrace);
      if (!mounted) return;
      if (mounted) {
        setState(() {
          _statusMessage = 'Animation failed';
        });
      }
      ScaffoldMessenger.of(
        context,
      ).showSnackBar(SnackBar(content: Text('Animation failed: $error')));
    } finally {
      if (mounted) setState(() => _isGenerating = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: CustomScrollView(
          slivers: [
            SliverToBoxAdapter(child: _buildHeader()),
            SliverToBoxAdapter(child: _buildStudio()),
            SliverToBoxAdapter(child: _buildRecent()),
            const SliverPadding(padding: EdgeInsets.only(bottom: 28)),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader() => Padding(
    padding: const EdgeInsets.fromLTRB(22, 14, 22, 4),
    child: Row(
      children: [
        Container(
          width: 36,
          height: 36,
          decoration: BoxDecoration(
            color: const Color(0xFF18232B),
            borderRadius: BorderRadius.circular(12),
          ),
          child: const Icon(
            Icons.auto_awesome,
            color: Color(0xFFF5C768),
            size: 20,
          ),
        ),
        const SizedBox(width: 10),
        const Expanded(
          child: Text(
            'HeadMotion',
            style: TextStyle(fontSize: 20, fontWeight: FontWeight.w700),
          ),
        ),
        IconButton(
          icon: const Icon(Icons.settings_outlined, color: Color(0xFF18232B)),
          onPressed: _showServerConfigDialog,
          tooltip: 'Server Settings',
        ),
      ],
    ),
  );

  void _showServerConfigDialog() {
    final controller = TextEditingController(text: ApiConfig.baseUrl);
    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Server Settings'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('RunPod Server Base URL:'),
            const SizedBox(height: 8),
            TextField(
              controller: controller,
              decoration: const InputDecoration(
                border: OutlineInputBorder(),
                hintText: 'https://xxx-8891.proxy.runpod.net',
              ),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () {
              ApiConfig.setCustomUrl(ApiConfig.defaultBaseUrl);
              setState(() {});
              Navigator.pop(context);
            },
            child: const Text('Reset Default'),
          ),
          ElevatedButton(
            onPressed: () {
              ApiConfig.setCustomUrl(controller.text);
              setState(() {});
              Navigator.pop(context);
            },
            child: const Text('Save'),
          ),
        ],
      ),
    );
  }

  Widget _buildStudio() => Padding(
    padding: const EdgeInsets.symmetric(horizontal: 22),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text(
          'YOUR PORTRAIT',
          style: TextStyle(
            fontFamily: 'Arial',
            fontSize: 10,
            letterSpacing: 1.5,
            fontWeight: FontWeight.w800,
            color: Color(0xFFCE6548),
          ),
        ),
        const SizedBox(height: 8),
        _portraitTile(),
        if (_sourceBytes != null) ...[
          const SizedBox(height: 14),
          const Text(
            'Animate the face',
            style: TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 8),
          _actionGrid(),
        ],
      ],
    ),
  );

  Widget _portraitTile() => GestureDetector(
    onTap: _chooseSource,
    child: Container(
      height: 150,
      width: double.infinity,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(18),
        color: const Color(0xFFE9E4D9),
      ),
      child: _sourceBytes == null
          ? Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Container(
                  width: 40,
                  height: 40,
                  decoration: BoxDecoration(
                    color: const Color(0xFFCE6548),
                    borderRadius: BorderRadius.circular(14),
                  ),
                  child: const Icon(
                    Icons.add_a_photo_outlined,
                    color: Colors.white,
                    size: 22,
                  ),
                ),
                const SizedBox(height: 6),
                const Text(
                  'Add a portrait',
                  style: TextStyle(fontSize: 15, fontWeight: FontWeight.w700),
                ),
                const SizedBox(height: 2),
                const Text(
                  'Camera or gallery',
                  style: TextStyle(
                    fontFamily: 'Arial',
                    color: Colors.blueGrey,
                    fontSize: 12,
                  ),
                ),
              ],
            )
          : ClipRRect(
              borderRadius: BorderRadius.circular(18),
              child: Stack(
                fit: StackFit.expand,
                children: [
                  Image.memory(_sourceBytes!, fit: BoxFit.fitHeight),
                  Align(
                    alignment: Alignment.bottomLeft,
                    child: Container(
                      margin: const EdgeInsets.all(8),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 4,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.black87,
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: const Text(
                        'Tap to replace',
                        style: TextStyle(
                          color: Colors.white,
                          fontFamily: 'Arial',
                          fontSize: 11,
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
    ),
  );

  Widget _actionGrid() => GridView.builder(
    shrinkWrap: true,
    physics: const NeverScrollableScrollPhysics(),
    itemCount: _actions.length,
    gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
      crossAxisCount: 3,
      mainAxisSpacing: 6,
      crossAxisSpacing: 6,
      childAspectRatio: 3.4,
    ),
    itemBuilder: (_, index) {
      final action = _actions[index];
      final isActive = _activeAction == action.$1;
      return FilledButton.icon(
        onPressed: _isGenerating ? null : () => _animate(action.$1),
        icon: Icon(isActive ? Icons.undo : action.$3, size: 13),
        label: Text(
          isActive ? '${action.$2} ↺' : action.$2,
          style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600),
        ),
        style: FilledButton.styleFrom(
          padding: EdgeInsets.zero,
          minimumSize: const Size(0, 32),
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          backgroundColor: isActive
              ? const Color(0xFF2E7D32)
              : (index < 4 ? const Color(0xFF18232B) : const Color(0xFFCE6548)),
          foregroundColor: Colors.white,
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
        ),
      );
    },
  );

  Widget _buildRecent() => Padding(
    padding: const EdgeInsets.fromLTRB(22, 24, 22, 0),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text(
          'Preview',
          style: TextStyle(fontSize: 22, fontWeight: FontWeight.w700),
        ),
        const SizedBox(height: 8),
        Container(
          height: 480,
          width: double.infinity,
          padding: const EdgeInsets.all(8),
          clipBehavior: Clip.antiAlias,
          decoration: BoxDecoration(
            color: const Color(0xFFE9E4D9),
            borderRadius: BorderRadius.circular(18),
          ),
          child: Stack(
            fit: StackFit.expand,
            children: [
              if (_resultBytes != null)
                Image.memory(
                  _resultBytes!,
                  key: ValueKey(_resultBytes.hashCode),
                  fit: BoxFit.fill,
                )
              else if (_sourceBytes != null)
                Image.memory(
                  _sourceBytes!,
                  key: ValueKey(_sourceBytes.hashCode),
                  fit: BoxFit.fill,
                ),
              if (_videoController != null &&
                  _videoController!.value.isInitialized)
                FittedBox(
                  fit: BoxFit.fill,
                  child: SizedBox(
                    width: _videoController!.value.size.width > 0
                        ? _videoController!.value.size.width
                        : 512,
                    height: _videoController!.value.size.height > 0
                        ? _videoController!.value.size.height
                        : 512,
                    child: VideoPlayer(_videoController!),
                  ),
                ),
              if (_videoController == null && _sourceBytes == null)
                const Center(
                  child: Text(
                    'Your animated result will appear here',
                    style: TextStyle(
                      fontFamily: 'Arial',
                      color: Colors.blueGrey,
                    ),
                  ),
                ),
            ],
          ),
        ),
        if (_isGenerating)
          const Padding(
            padding: EdgeInsets.only(top: 12),
            child: LinearProgressIndicator(color: Color(0xFFCE6548)),
          ),
        if (_statusMessage != null && _statusMessage!.isNotEmpty)
          Padding(
            padding: const EdgeInsets.only(top: 12),
            child: Text(
              _statusMessage!,
              style: const TextStyle(
                fontFamily: 'Arial',
                color: Colors.black87,
                fontSize: 14,
              ),
            ),
          ),
      ],
    ),
  );
}

class _RightEdgeClipper extends CustomClipper<Rect> {
  final double clipRightPixels;
  _RightEdgeClipper(this.clipRightPixels);

  @override
  Rect getClip(Size size) {
    return Rect.fromLTRB(0, 0, size.width - clipRightPixels, size.height);
  }

  @override
  bool shouldReclip(covariant _RightEdgeClipper oldClipper) =>
      oldClipper.clipRightPixels != clipRightPixels;
}
