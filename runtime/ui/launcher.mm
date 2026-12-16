// Start screen, shown before a game boots: Spaceship's name in flowers over the picked game's ground, a glass bubble per game
// (spaceship_ui.h), and a row with Settings, Buy Me a Coffee and Quit. A bubble plays its game; until that game is set up it
// asks for the player's own files instead. Nothing of the games ships with Spaceship: the player picks the folder with
// their own game files (v1.1.0), we check the main module's build id, copy the files and build the game code.
//
// Skipped with --play, LARECOMP_NO_LAUNCHER=1, or any scripted test run (LARECOMP_INPUT): tests boot straight in.
// The in-game menu's "Quit to Start Screen" comes back here without leaving the process (runtime/main.c reboots the game).
#include <SDL3/SDL.h>
#include <ctype.h>
#include <dirent.h>
#include <pthread.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <algorithm>
#include <atomic>
#include <thread>

#include "../title.h"
#include "../package.h"
#include "imgui.h"
#include "imgui_internal.h"  // (SetKeyOwner)
#include "option_rows.h"
#include "spaceship_ui.h"
#include "osk.h"
#include "theme.h"
#include "imgui_impl_vulkan.h"
#include "imgui_impl_sdl3.h"

extern "C" {
#include "platform.h"
#include "paths.h"
#include "gamebuild.h"
#include "launcher_cli.h"
#include "gamelib.h"
#include "romfs_build.h"
#include "nup.h"
#include "saveimport.h"
#include "save_sync.h"
#include "settings.h"
#include "update.h"
#include "input_bind.h"
void controls_bindings_draw(float scale);  // ui/controls_ui.mm
void ui_window_init(void);
SDL_Window *ui_window(void);
// runtime/nvn/vulkan: window frames and ImGui plumbing
bool vk_frame_begin(const float clear[4]);
void vk_frame_end(const char *shot_path);
void *vk_frame_cmd(void);
bool vk_imgui_backend_init(void);
void vk_imgui_backend_shutdown(void);
void vk_preload_start(void);  // runtime/nvn/vulkan/exec.c: Video > Pre-load shaders
bool vk_preload_progress(int *done, int *total);
void vk_preload_seed_progress(int *done, int *total);  // (its first step: the shipped shader list's programs found)
void vk_log_window_event(const SDL_Event *e, bool start_screen);  // ([window] lines)
}

// ---- freeze watch: the start screen's loop says which step it's in, and a thread logs a [stall] line when one step
// takes over 250 ms (which step, how long, and on Windows the main thread's stack), then how long it took once it
// goes on. A player's start screen froze for good after they minimized it, and its log said nothing (issue #1).
static std::atomic<const char *> g_ls_step{nullptr};  // (nullptr: not on the start screen)
static std::atomic<uint64_t> g_ls_since{0};           // when that step began (plat_now_ns)
static void ls_step(const char *s) {
    g_ls_since.store(plat_now_ns());  // (before the step: the watch reads the step first)
    g_ls_step.store(s);
}

static void ls_watch_start(void) {
    static bool started;
    if (started) return;
    started = true;
    static PlatThread main_thread = plat_thread_current();
    std::thread([] {
        const uint64_t limit = 250000000ull;
        int logged = 0;
        uint64_t stuck_since = 0;  // (the start of the step reported stuck; 0: none)
        const char *stuck_step = nullptr;
        for (;;) {
            plat_sleep_until_ns(plat_now_ns() + 50000000ull);
            const char *s = g_ls_step.load();
            uint64_t since = g_ls_since.load(), now = plat_now_ns();
            if (stuck_since && (since != stuck_since || !s)) {
                fprintf(stderr, "[stall] start screen went on after about %.0f ms (%s)\n", (now - stuck_since) / 1e6, stuck_step);
                stuck_since = 0;
            }
            if (!s || stuck_since || since > now || now - since < limit || logged >= 20) continue;
            stuck_since = since, stuck_step = s;
            uint64_t pcs[32];
            int n = plat_thread_stack(main_thread, pcs, 32);
            std::string stack;
            for (int i = 0; i < n; i++) {
                char b[128];
                plat_pc_name(pcs[i], b, sizeof b);
                stack += i ? ", " : "; main thread: ";
                stack += b;
            }
            fprintf(stderr, "[stall] start screen stuck %s for %.0f ms so far%s\n", s, (now - since) / 1e6, stack.c_str());
            if (++logged == 20) fprintf(stderr, "[stall] (no more start screen stall lines this session)\n");
        }
    }).detach();
}

#define BUILD_ID (title_now()->build_id)  // (the game picked: runtime/title.c)
// The release tag this build is (also names the release files; Makefile / tools/bundle_macos.sh / make_dmg.sh read
// it): v<major>.<minor>.<patch>; playtest builds add a letter (v0.1.0a). The start screen asks GitHub for the newest
// release (runtime/update.c).
#define LARECOMP_VERSION "v0.0.2"
extern "C" const char *rt_version(void) { return LARECOMP_VERSION; }  // (the log's first line: runtime/main.c)
extern "C" void input_gamecube_update(void);  // runtime/hle/input.c
// The project's Discord server (the README's invite): the start screen's DISCORD. Chat and news only - bug reports go
// on GitHub Issues (Settings: Report a bug)
#define DISCORD_INVITE ""  // (empty: the start screen shows no DISCORD)
// Where players can support the project (the README's Buy Me a Coffee badge): the start screen's BUY ME A COFFEE
#define SUPPORT_URL "https://buymeacoffee.com/rengar"

// "Alpha 1" / "Beta 2" / "Version 1.0.0"
static std::string tag_label(const std::string &t) {
    int n;
    char end;
    if (sscanf(t.c_str(), "alpha_%d%c", &n, &end) == 1) return "Alpha " + std::to_string(n);
    if (sscanf(t.c_str(), "beta_%d%c", &n, &end) == 1) return "Beta " + std::to_string(n);
    return "Version " + (t.size() > 1 && t[0] == 'v' ? t.substr(1) : t);
}

// ------------------------------------------------------------------ game files
static std::string g_root;  // extracted game: <root>/exefs, <root>/romfs

static bool file_exists(const std::string &p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

// The copied game files alone ("" = there), without the game code built from them
static std::string check_copied_files(const std::string &root) {
    FILE *f = fopen((root + "/exefs/main").c_str(), "rb");
    if (!f) return "No game files";
    uint8_t id[8] = {0};
    fseek(f, 0x40, SEEK_SET);
    size_t n = fread(id, 1, 8, f);
    fclose(f);
    if (n != 8 || memcmp(id, BUILD_ID, 8)) return std::string("Wrong game version (needs ") + title_now()->name + " v" + title_now()->version + ")";
    if (!file_exists(root + "/romfs/" + title_now()->marker)) return "Game data missing";
    return "";
}

// The game's own data files all in a romfs folder (runtime/romfs_files.h; 9959 stat calls, so not every frame): "" =
// yes, else how many are missing, with the first few (issue #34: a romfs 20 files short crashed as the game started)
static std::string missing_game_data(const std::string &romfs) {
    struct Ctx { std::string names; int n; } c = {"", 0};
    int missing = romfs_check_files(romfs.c_str(), NULL, [](void *p, const char *path, long long have, unsigned long long) {
        Ctx *c = (Ctx *)p;
        if (have >= 0 || c->n++ >= 3) return;
        c->names += (c->names.empty() ? "" : ", ") + std::string(path);
    }, &c);
    if (!missing) return "";
    return std::to_string(missing) + " of the game's " + std::to_string(romfs_game_file_count()) + " files missing: " +
           c.names + (missing > 3 ? "..." : "");
}

static const char *const FILES_INCOMPLETE = "Game files incomplete";  // (check_game_files)

// "" = ready to play, else what is wrong (detail: for FILES_INCOMPLETE, which files)
static std::string check_game_files(const std::string &root, std::string *detail = NULL) {
    std::string why = check_copied_files(root);
    if (why.empty()) {
        std::string m = missing_game_data(root + "/romfs");
        if (!m.empty()) {
            if (detail) *detail = m;
            return FILES_INCOMPLETE;
        }
    }
    if (why.empty() && !gamelib_present(root.c_str())) return "Game code not built yet";
    return why;
}

// The games: each one's state as check_game_files says it ("" ready), kept here so a frame doesn't look at thousands of
// files. The one picked is runtime/title.h's, with its folder in g_root: everything below about "the game" means it.
static std::string g_state[TITLE_COUNT], g_short[TITLE_COUNT];  // (g_short: FILES_INCOMPLETE, which files)
static bool g_has_files[TITLE_COUNT];  // its files are there, of the right version (the game code may not be)
static bool g_tried[TITLE_COUNT];      // its game code was built again by itself once since the program started
static void make_root(void) { mkdir("extracted", 0755), mkdir(g_root.c_str(), 0755); }  // (extracted/<game>)
static void pick_title(int i) { title_set(i), g_root = title_root(i); }
static void check_title(void) {  // the one picked
    int i = title_index();
    g_short[i].clear();
    g_state[i] = check_game_files(g_root, &g_short[i]);
    g_has_files[i] = check_copied_files(g_root).empty() && g_state[i] != FILES_INCOMPLETE;
}
static void check_titles(void) {
    int was = title_index();
    for (int i = 0; i < TITLE_COUNT; i++) if (title_in_package(i)) pick_title(i), check_title();
    pick_title(was);
}
static spaceship::Stage title_stage(int i) { return g_state[i].empty() ? spaceship::FLOWER : g_has_files[i] ? spaceship::BUD : spaceship::LEAF; }

// v0.0.7 - v0.0.10 could set up from a game package (NSP / XCI), its game data read from the package as the game
// played. That's gone: what such a setup left (romfs.src, which said how to read the package) is deleted, and the start
// screen asks for the extracted folders instead. true: there was one.
static bool remove_package_setup(void) {
    bool had = false;
    for (const char *n : {"romfs.src", "romfs.src.tmp"})
        if (file_exists(g_root + "/" + n)) {
            had = true;
            if (rt_remove_game_file(g_root.c_str(), n)) fprintf(stderr, "[launcher] removed %s (a game package setup)\n", n);
        }
    return had;
}

// Updates keep the game files: in the same data root (macOS, Linux; on Windows a copy unpacked over the earlier one)
// only the game code is built again, by itself on the start screen (an update changes what it's built from); a
// Windows copy unpacked into another folder takes an earlier copy's files instead (paths.h rt_earlier_copies), and
// its saves and settings.
static std::string g_earlier;  // that copy's data root ("" = none: this one has game files, or there's none)
static void find_earlier_copy(void) {
    g_earlier.clear();
    if (check_copied_files(g_root) != "No game files") return;
    char roots[8][1100];
    int n = rt_earlier_copies(roots, 8);
    for (int i = 0; i < n && g_earlier.empty(); i++)
        if (check_copied_files(std::string(roots[i]) + "/" + title_root(title_index())).empty()) g_earlier = roots[i];
}

static std::string parent_dir(const std::string &p) {
    size_t i = p.find_last_of("/\\");
    return i == std::string::npos ? "." : p.substr(0, i);
}

// ------------------------------------------------------------------ setup (background thread)
// The player brings their own game files: a folder holding exefs/ and romfs/. They're copied into the data root (APFS
// clones / hard links where the file system allows); the game reads romfs/ in place (runtime/services/fs.c).
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static std::string g_src;           // the picked folder
static std::string g_job;           // current setup step / result for the status line
static std::string g_job_hint;      // a failure: what to do about it (shown under it)
static bool g_busy, g_job_failed;
static bool g_confirm_delete;       // game-files page: "Delete the game files?" shown

static void set_job(const std::string &s, bool failed = false, const std::string &hint = "") {
    pthread_mutex_lock(&g_lock);
    g_job = s;
    g_job_failed = failed;
    g_job_hint = hint;
    pthread_mutex_unlock(&g_lock);
}

// Setup failures: a short headline and what to do next (also LARECOMP_LAUNCHER_SHOT=<f>:fail<1-11>, screenshots);
// detail: which files, after the hint
enum { FAIL_NOT_FOUND = 1, FAIL_UNUSABLE, FAIL_COPY, FAIL_VERSION, FAIL_MISSING, FAIL_BUILD, FAIL_NO_EXEFS, FAIL_NO_ROMFS,
       FAIL_PACKAGE, FAIL_BUILD_ALL_CORES, FAIL_CUT_SHORT, FAIL_COUNT };
static void set_failure(int k, const std::string &detail = "") {
    static const char *const head[] = {"", "No game files found in that folder", "Those files can't be used",
                                       "Setup didn't finish", "Wrong version of the game", "Game files incomplete",
                                       "The game code didn't build", "Found the romfs, but no exefs",
                                       "Found the exefs, but no romfs", "That game package can't be read",
                                       "The game code didn't build", "Setup didn't finish last time"};
    static const char *const hint[] = {
        "",
        "Choose the folder that holds the game's extracted exefs and romfs folders.",
        "Game packages (NSP, XCI) can't be used: choose the folder that holds the game's extracted exefs and romfs "
        "folders, or a .nup package of the game.",
        "Make sure there's about 16 GB free and try again.",
        "Spaceship needs the game's last version (Pikmin 1 and 2: 1.1.0, Pikmin 3 Deluxe: 1.1.3): install its update "
        "(in Ryujinx: right-click the game, Manage "
        "Title Updates) before extracting the game's data.",
        "Some of the game's files are missing. Extract the game's romfs again (in Ryujinx: right-click the game, "
        "Extract Data -> RomFS) and choose that folder.",
        "Make sure there's about 2 GB free and try again. If it keeps happening, report it on GitHub.",
        // (issue #8: a romfs alone chosen, "no game files" didn't say what was missing)
        "The game's code is in its exefs folder (main, main.npdm), extracted apart from the romfs: in Ryujinx, "
        "right-click the game, Extract Data -> ExeFS. Put the exefs and romfs folders side by side and choose either "
        "one, or the folder holding both.",
        "The game's data is in its romfs folder (Pikmin 1 and 2: the folders data and pikmin12 inside; Pikmin 3 "
        "Deluxe: CMCmn and USEng), extracted apart from "
        "the exefs: in Ryujinx, right-click the game, Extract Data -> RomFS. Put the exefs and romfs folders side by "
        "side and choose either one, or the folder holding both.",
        "It may be incomplete or damaged: copy it again, or choose the folder with the game's extracted exefs and "
        "romfs instead.",
        // (all cores at full load: what an unstable processor fails under - build_game_code)
        "Setup used all of your processor's cores, which some PCs can't keep up. Turn off \"Use all processor cores\" "
        "and set up again: it takes longer but is easier on the processor. If it still fails, make sure there's about "
        "2 GB free, and report it on GitHub.",
        "Setup was cut short while it was using all of your processor's cores. If your PC froze, restarted or shut "
        "down, turn off \"Use all processor cores\" and set up again: it takes longer but is easier on the processor."};
    static_assert(sizeof head / sizeof *head == FAIL_COUNT && sizeof hint / sizeof *hint == FAIL_COUNT, "a line each");
    if (k >= 1 && k < FAIL_COUNT) set_job(head[k], true, detail.empty() ? hint[k] : std::string(hint[k]) + " (" + detail + ")");
}

static bool is_dir(const std::string &p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// exefs: the folder with main and main.npdm; romfs: the folder with the game's own data folder (Title marker). Found
// in the picked folder or a few levels below it (some folder layouts nest them). unusable: game packages there (NSP,
// XCI, NSZ, XCZ, NCA), which Spaceship doesn't read.
static void find_game(const std::string &dir, int depth, std::string &exefs, std::string &romfs, bool &unusable) {
    if (depth > 4 || (!exefs.empty() && !romfs.empty())) return;
    if (exefs.empty() && file_exists(dir + "/main") && file_exists(dir + "/main.npdm")) exefs = dir;
    if (romfs.empty() && is_dir(dir + "/" + title_now()->marker)) romfs = dir;
    DIR *d = opendir(dir.c_str());
    if (!d) return;
    std::vector<std::string> sub;
    while (struct dirent *e = readdir(d)) {
        std::string n = e->d_name;
        if (n[0] == '.') continue;
        std::string ext = n.size() > 4 ? n.substr(n.size() - 4) : "";
        for (auto &ch : ext) ch = (char)tolower((unsigned char)ch);
        if (ext == ".xci" || ext == ".nsp" || ext == ".nca" || ext == ".nsz" || ext == ".xcz") unusable = true;
        if (n != title_now()->marker && is_dir(dir + "/" + n)) sub.push_back(dir + "/" + n);
    }
    closedir(d);
    std::sort(sub.begin(), sub.end());
    for (auto &s : sub) find_game(s, depth + 1, exefs, romfs, unusable);
}

// The ExeFS's own files (main, main.npdm, rtld, sdk, subsdk0-9): an exefs and a romfs extracted into one folder are
// told apart by them (issue #25: setup copied the whole folder as both, 7 GB twice where nothing is shared)
static bool is_exefs_file(const char *n, bool dir) {
    return !dir && (!strcmp(n, "main") || !strcmp(n, "main.npdm") || !strcmp(n, "rtld") || !strcmp(n, "sdk") ||
                    (!strncmp(n, "subsdk", 6) && n[6] >= '0' && n[6] <= '9' && !n[7]));
}
static bool not_exefs_file(const char *n, bool dir) { return !is_exefs_file(n, dir); }

static bool build_id_ok(const std::string &main_path) {
    FILE *f = fopen(main_path.c_str(), "rb");
    if (!f) return false;
    uint8_t id[8] = {0};
    fseek(f, 0x40, SEEK_SET);
    size_t n = fread(id, 1, 8, f);
    fclose(f);
    return n == 8 && !memcmp(id, BUILD_ID, 8);
}

// progress (the overlay's bar): the romfs copy (bytes)
static std::atomic<unsigned long long> g_done, g_total;
// The bar: copying is a tenth, building the game code (runtime/gamebuild.c) the rest (the two can run at once)
static std::atomic<unsigned long long> g_phase_base;
static std::atomic<float> g_build_frac{-1};  // -1: not building
static std::atomic<bool> g_copy_skipped;                  // (only the game code to build: the bar is all of that)
static std::atomic<float> g_copy_share{0.1f};            // (1: an earlier copy's game code is used, nothing to build)
// what the setup does, for the overlay's words: from the player's folder, the game code again after an update, an
// earlier copy's files (find_earlier_copy, or such a folder picked)
enum { SETUP_NEW, SETUP_UPDATE, SETUP_EARLIER };
static std::atomic<int> g_setup_kind{SETUP_NEW};
static void setup_progress(uint64_t done, uint64_t) { g_done = g_phase_base + done; }
static void build_progress(double f, const char *step) {
    g_build_frac = (float)f;
    static const char *last;
    if (step != last) last = step, set_job(step);
}
static float extract_progress(void) {  // (the copy and the build can run at once: copy_romfs)
    unsigned long long t = g_total, d = g_done;
    float s = g_copy_share, b = g_build_frac < 0 ? 0 : g_build_frac.load();
    float copied = t ? (float)((double)d / (double)t) : g_build_frac >= 0 ? 1 : 0;
    float f = g_copy_skipped ? b : s * copied + (1 - s) * b;
    return f < 0 ? 0 : f > 0.99f ? 0.99f : f;
}

// Builds the game code from the copied files (a few minutes); false = failed (the job line says so).
// Compiles at once, a GB of RAM each with 2 left over: with "Use all processor cores" (on by default: the Setup page,
// Settings > Prelaunch) one per logical core else half of them, about
// one per physical core, at most 16: every core at full load for minutes is what brings down a PC with an unstable CPU
// (2026-10-31, an i9-14900K on a 2023 BIOS: 32 compiles, corrected machine-check errors all through, then a fatal one
// and a reboot, twice), and the PC stays usable meanwhile. LARECOMP_BUILD_JOBS=<n> sets it.
// A build on all cores leaves ALL_CORES_MARK until it ends or Spaceship quits: still there at the next start, that
// setup was cut short (a crash, a freeze, a restart), and the start screen says to turn the option off instead of
// setting up again by itself; a headless setup (--prepare) takes half the cores that once.
static const char *const ALL_CORES_MARK = ".spaceship-setup-all-cores";  // (in the data root)
static void remove_all_cores_mark(void) { remove(ALL_CORES_MARK); }
static bool g_half_cores_once;  // (--prepare after a setup on all cores was cut short)
static std::string g_prepare_source;  // headless setup's validated source
// where the last headless setup of the game picked came from (one per game: a setup of both, --spaceship1= and
// --spaceship2=, keeps both)
static std::string setup_source_file(void) { return std::string(".spaceship-setup-source-") + title_now()->key; }
static bool note_setup_source(void) {
    if (g_prepare_source.empty()) return true;
    std::string name = setup_source_file(), tmp = name + ".tmp";
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = fwrite(g_prepare_source.data(), 1, g_prepare_source.size(), f) == g_prepare_source.size();
    ok = fclose(f) == 0 && ok;
    return ok && plat_replace_file(tmp.c_str(), name.c_str());
}

static bool build_game_code(void) {
    // Only record a source after its staged files passed validation. A failed pick must never certify old files.
    if (!note_setup_source()) { set_failure(FAIL_COPY); return false; }
    int cores = SDL_GetNumLogicalCPUCores(), ram_gb = SDL_GetSystemRAM() / 1024;
    const char *e = getenv("LARECOMP_BUILD_JOBS");
    bool all = g_settings.setup_all_cores && !g_half_cores_once && !e;
    int jobs = all ? cores : cores / 2 > 16 ? 16 : cores / 2;
    if (jobs > ram_gb - 2) jobs = ram_gb - 2;
    if (e) jobs = atoi(e);
    if (jobs < 1) jobs = 1;
    fprintf(stderr, "[launcher] game code: %d compiles at once (%s; %d logical cores, %d GB of RAM)\n", jobs,
            e ? "LARECOMP_BUILD_JOBS" : all ? "all processor cores" : "half the processor cores", cores, ram_gb);
    remove_all_cores_mark();  // (an earlier setup's, cut short: this one is under way)
    if (all) {
        static bool registered;
        if (!registered) registered = true, atexit(remove_all_cores_mark);  // (quitting mid-setup isn't a crash)
        if (FILE *f = fopen(ALL_CORES_MARK, "wb")) fprintf(f, "%d compiles\n", jobs), fclose(f);
    }
    GameBuildOpts o = {build_progress, jobs};
    char why[256] = "";
    g_build_frac = 0;
    bool ok = gamebuild_run(g_root.c_str(), &o, why, sizeof why);
    if (all) remove_all_cores_mark();
    if (!ok) {
        fprintf(stderr, "[launcher] game code: %s\n", why);
        set_failure(all ? FAIL_BUILD_ALL_CORES : FAIL_BUILD);
    }
    return ok;
}

// A romfs copied into this copy's (the exefs first, by the caller); with build, the game code built meanwhile: the
// generator reads only the exefs, and the copy is disk work while the build is processor work, so a setup takes about as
// long as the build alone (the copy is seconds from an NVMe drive, minutes from a hard disk or an SD card).
// false = failed (the job line says which).
static bool copy_romfs(const std::string &from, bool (*keep)(const char *, bool), bool build) {
    struct Copy {
        std::string from, to;
        bool (*keep)(const char *, bool);
        bool ok;
        std::atomic<bool> done;
    } c{from, g_root + "/romfs", keep, false, {false}};
    auto run = [](void *p) -> void * {
        Copy *c = (Copy *)p;
        uint64_t t0 = plat_now_ns();
        c->ok = romfs_copy_tree_filtered(c->from.c_str(), c->to.c_str(), setup_progress, c->keep);
        fprintf(stderr, "[launcher] romfs %s in %.1f s (%.1f GB)\n", c->ok ? "copied" : "copy failed",
                (double)(plat_now_ns() - t0) / 1e9, (double)g_done / 1e9);
        c->done = true;
        return NULL;
    };
    pthread_t th;
    bool apart = build && pthread_create(&th, NULL, run, &c) == 0;
    if (!apart) run(&c);  // (no thread: one after the other)
    bool built = !build || ((apart || c.ok) && build_game_code());
    if (apart) {
        if (built && !c.done) set_job("Copying the game files...");  // (the build done first: a slow disk)
        pthread_join(th, NULL);
    }
    if (!c.ok) {
        set_failure(FAIL_COPY);
        return false;
    }
    return built;  // (else build_game_code said why)
}

// The game files of another copy (an earlier version's game dir, `from`) as they were set up there: hard links where
// the file system allows (no second copy; that copy stays as it was), and its game code when this build can load it.
// (Not an older version's romfs.bin: the game reads romfs/ itself.)
static bool take_copy(const std::string &from) {
    g_setup_kind = SETUP_EARLIER;
    std::string lib = from + "/" GAMELIB_NAME;
    bool reuse_code = gamelib_current(lib.c_str());
    g_copy_share = reuse_code ? 1.0f : 0.1f;
    rt_remove_game_files(g_root.c_str());  // (an interrupted setup's)
    make_root();
    unsigned long long rbytes = romfs_dir_bytes((from + "/romfs").c_str());
    g_total = rbytes;
    set_job("Bringing over your game files...");
    fprintf(stderr, "[launcher] game files from %s%s\n", from.c_str(), reuse_code ? " (game code too)" : "");
    if (!romfs_copy_tree((from + "/exefs").c_str(), (g_root + "/exefs").c_str(), NULL)) {
        set_failure(FAIL_COPY);
        return false;
    }
    if (!copy_romfs(from + "/romfs", NULL, !reuse_code)) return false;
    g_phase_base = rbytes, g_done = rbytes;
    if (!reuse_code) return true;  // (built meanwhile)
    if (romfs_copy_file(lib.c_str(), (g_root + "/" GAMELIB_NAME).c_str(), NULL) &&
        romfs_copy_file((lib + ".id").c_str(), (g_root + "/" GAMELIB_NAME ".id").c_str(), NULL))
        return true;
    g_copy_share = 0.1f;
    return build_game_code();
}

// A .nup game package (runtime/nup.c: the game's files packed, nothing encrypted) chosen instead of the folders: its
// v1.1.0 title's exefs and romfs unpacked into Spaceship's copy, as a folder's are copied, then the same checks
static void nup_progress(uint64_t done, uint64_t total) { g_total = total, g_done = done; }
static bool take_package(const std::string &path) {
    rt_remove_game_files(g_root.c_str());  // (an earlier or interrupted setup's; removes the folder too)
    make_root();
    set_job("Unpacking the game package...");
    fprintf(stderr, "[launcher] game files from the package %s\n", path.c_str());
    char why[300] = "";
    int r = nup_extract(path.c_str(), BUILD_ID, 8, (g_root + "/exefs").c_str(), (g_root + "/romfs").c_str(),
                        nup_progress, why, sizeof why);
    if (r != NUP_OK) {
        fprintf(stderr, "[launcher] the package: %s\n", why);
        set_failure(r == NUP_VERSION ? FAIL_VERSION : r == NUP_WRITE ? FAIL_COPY : FAIL_PACKAGE, why);
        return false;
    }
    std::string m = missing_game_data(g_root + "/romfs");
    if (!m.empty()) { set_failure(FAIL_MISSING, m); return false; }
    g_phase_base = g_total.load(), g_done = g_total.load();
    return build_game_code();
}

// The one .nup package in a folder, top level ("" = none, or more than one)
static std::string package_in(const std::string &dir) {
    DIR *d = opendir(dir.c_str());
    if (!d) return "";
    std::string found;
    int n = 0;
    while (struct dirent *e = readdir(d)) {
        std::string name = e->d_name, path = dir + "/" + name;
        if (name[0] != '.' && !is_dir(path) && nup_is_package(path.c_str())) found = path, n++;
    }
    closedir(d);
    return n == 1 ? found : "";
}

static void prepare_game(void) {
    std::string src;
    pthread_mutex_lock(&g_lock);
    src = g_src;
    pthread_mutex_unlock(&g_lock);
    g_done = 0, g_total = 0, g_phase_base = 0, g_build_frac = -1, g_copy_skipped = false, g_copy_share = 0.1f;
    g_setup_kind = SETUP_NEW;
    std::string exefs, romfs;
    bool unusable = false;  // (game packages rather than its files)
    if (src.empty() && check_copied_files(g_root).empty()) {  // copied already (an update needs new game code)
        {
            std::string detail;  // (short of files: no use building the game code for them)
            if (check_game_files(g_root, &detail) == FILES_INCOMPLETE) { set_failure(FAIL_MISSING, detail); goto done; }
        }
        g_copy_skipped = true;
        if (file_exists(g_root + "/" GAMELIB_NAME ".id")) g_setup_kind = SETUP_UPDATE;  // (else a first setup cut short)
        if (!build_game_code()) goto done;
        goto check;
    }
    if (src.empty() && !g_earlier.empty()) {  // none here, an earlier copy's (find_earlier_copy)
        if (!take_copy(g_earlier + "/" + title_root(title_index()))) goto done;
        goto check;
    }
    if (!src.empty() && !is_dir(src)) {  // a file chosen: a game package
        if (!nup_is_package(src.c_str())) { set_failure(FAIL_UNUSABLE); goto done; }
        if (!take_package(src)) goto done;
        goto check;
    }
    set_job("Looking for the game files...");
    find_game(src, 0, exefs, romfs, unusable);
    if (exefs.empty() && romfs.empty()) {  // no folders there, but a package (.nup)
        std::string pkg = package_in(src);
        if (!pkg.empty()) {
            if (!take_package(pkg)) goto done;
            goto check;
        }
    }
    // one of the two chosen itself (romfs/ or exefs/): the other is usually beside it (not another game's beside it)
    if (exefs.empty() != romfs.empty()) {
        std::string e = exefs, r = romfs;
        bool u = false;
        find_game(parent_dir(src), 3, e, r, u);
        if (exefs.empty() && !e.empty() && build_id_ok(e + "/main")) exefs = e;
        if (romfs.empty()) romfs = r;
    }
    if (exefs.empty() || romfs.empty()) {
        set_failure(unusable && exefs.empty() && romfs.empty() ? FAIL_UNUSABLE : exefs.empty() && !romfs.empty() ? FAIL_NO_EXEFS :
                    romfs.empty() && !exefs.empty() ? FAIL_NO_ROMFS : FAIL_NOT_FOUND);
        goto done;
    }
    if (!build_id_ok(exefs + "/main")) { set_failure(FAIL_VERSION); goto done; }
    {
        std::string m = missing_game_data(romfs);  // (the chosen romfs short of files: said before copying any)
        if (!m.empty()) { set_failure(FAIL_MISSING, m); goto done; }
    }
    {
        // (the picked folder can't be Spaceship's own copy: setting up again deletes that first)
        char a[4096], b[4096];
        make_root();
        if (realpath(exefs.c_str(), a) && realpath(g_root.c_str(), b) && !strncmp(a, b, strlen(b)) &&
            (a[strlen(b)] == '/' || a[strlen(b)] == '\\' || !a[strlen(b)])) {
            set_failure(FAIL_NOT_FOUND);
            goto done;
        }
        // another Spaceship's folder picked (an earlier version unpacked elsewhere): its files as set up there, and its
        // saves where this copy has none (its settings were read already: the window's)
        std::string dir = parent_dir(exefs);
        if (parent_dir(romfs) == dir && check_copied_files(dir).empty()) {
            if (!take_copy(dir)) goto done;
            rt_copy_saves(parent_dir(parent_dir(dir)).c_str(), false);
            goto check;
        }
        rt_remove_game_files(g_root.c_str());  // (an earlier or interrupted setup's; removes the folder too)
        make_root();
        unsigned long long rbytes = romfs_dir_bytes(romfs.c_str());
        g_total = rbytes;
        set_job("Copying the game files...");
        char re[4096], rr[4096];  // (the exefs and romfs extracted into one folder: each copy only its own files)
        bool one = realpath(exefs.c_str(), re) && realpath(romfs.c_str(), rr) && !strcmp(re, rr);
        if (one) fprintf(stderr, "[launcher] the exefs and romfs are one folder: copied apart\n");
        if (!romfs_copy_tree_filtered(exefs.c_str(), (g_root + "/exefs").c_str(), NULL, one ? is_exefs_file : NULL)) {
            set_failure(FAIL_COPY);
            goto done;
        }
        if (!copy_romfs(romfs, one ? not_exefs_file : NULL, true)) goto done;  // (and the game code built meanwhile)
        g_phase_base = rbytes, g_done = rbytes;
    }
check:
    {
        std::string detail, why = check_game_files(g_root, &detail);
        if (why.empty()) set_job("Game files ready."), rt_note_copy();
        else set_failure(why.find("version") != std::string::npos ? FAIL_VERSION : FAIL_MISSING, detail);
    }
done:
    pthread_mutex_lock(&g_lock);
    g_busy = false;
    pthread_mutex_unlock(&g_lock);
}

static void *extract_thread(void *) {
    prepare_game();
    return NULL;
}

extern "C" bool prime_game_ready(const char *root) { return check_game_files(root).empty(); }

// Reuse the UI's setup state and progress, but never initialize its SDL window, Vulkan, audio or dialogs.
static std::string setup_source(const char *source) {
    std::string path = source ? source : "", result = std::to_string(path.size()) + ":" + path + "\n";
    struct stat st;
    const char *names[] = {"", "/exefs/main", "/exefs/sdk", "/exefs/main.npdm", "/main", "/sdk", "/main.npdm"};
    for (const char *name : names)
        if (!path.empty() && !stat((path + name).c_str(), &st))
            result += std::string(name) + ":" + std::to_string((long long)st.st_size) + ":" +
                      std::to_string((long long)st.st_mtime) + "\n";
    return result + "0:\n0:\n";  // (two empty fields: a stamp written by an earlier version still matches)
}

// A headless setup of several games (runtime/main.c): this one is part <part> of <parts>, its progress a share of the
// whole, its messages named after its game
static int g_part, g_parts = 1;
extern "C" void prime_prepare_part(int part, int parts) { g_part = part, g_parts = parts > 0 ? parts : 1; }
static int progress_line(float progress, const std::string &what) {
    std::string m = g_parts > 1 ? std::string(title_now()->name) + ": " + what : what;
    return printf("progress %.4f %s\n", (g_part + progress) / g_parts, m.c_str()) < 0 || fflush(stdout) ? 1 : 0;
}

extern "C" int prime_prepare(const char *source) {
    g_root = title_root(title_index());
    g_src = source ? source : "";
    g_job_failed = false;
    g_job.clear();
    g_job_hint.clear();
    remove_package_setup();
    if (file_exists(ALL_CORES_MARK)) {  // (no one to ask here: half of them, once - build_game_code)
        remove_all_cores_mark();
        g_half_cores_once = true;
        fprintf(stderr, "[launcher] the last setup, on all processor cores, didn't finish: this one uses half of them\n");
    }
    std::string stamp = setup_source(source), previous;
    if (FILE *f = fopen(setup_source_file().c_str(), "rb")) {
        char buf[1024]; size_t n;
        while ((n = fread(buf, 1, sizeof buf, f))) previous.append(buf, n);
        fclose(f);
    }
    if (previous == stamp && check_copied_files(g_root).empty() &&
        (!is_dir(g_root + "/romfs") || missing_game_data(g_root + "/romfs").empty())) {
        if (prime_game_ready(g_root.c_str())) {
            const char *ini = getenv("LARECOMP_SETTINGS");
            if (!ini || !*ini) ini = "user/spaceship.ini";
            if (!file_exists(ini)) { settings_load(); settings_save(); }
            if (!file_exists(ini)) return 1;
            return progress_line(1, "Game files ready.");
        }
        g_src.clear();  // retry/rebuild game code from the already validated files
    }
    g_prepare_source = stamp;
    g_busy = true;
    pthread_t worker;
    if (pthread_create(&worker, NULL, extract_thread, NULL)) return 1;
    float last = -1;
    std::string last_job;
    uint64_t last_time = 0;
    for (;;) {
        pthread_mutex_lock(&g_lock);
        bool busy = g_busy, failed = g_job_failed;
        std::string job = g_job, hint = g_job_hint;
        pthread_mutex_unlock(&g_lock);
        float progress = extract_progress();
        uint64_t now = plat_now_ns();
        if (progress > last + 0.001f || job != last_job || now - last_time > 1000000000ull || !busy) {
            if (progress < last) progress = last;
            // A disconnected launcher's pipe means cancellation too (Linux SIGPIPE is ignored in main).
            if (progress_line(progress, job))
                exit(130);  // gamebuild's atexit handler ends its subprocess groups
            last = progress, last_job = job, last_time = now;
        }
        if (!busy) {
            pthread_join(worker, NULL);
            if (failed) fprintf(stderr, "[setup] %s: %s\n", job.c_str(), hint.c_str());
            if (failed || !prime_game_ready(g_root.c_str()) || !note_setup_source()) return 1;
            const char *ini = getenv("LARECOMP_SETTINGS");
            if (!ini || !*ini) ini = "user/spaceship.ini";
            if (!file_exists(ini)) { settings_load(); settings_save(); }
            if (!file_exists(ini)) return 1;
            return progress_line(1, "Game files ready.");
        }
        plat_sleep_until_ns(now + 100000000ull);
    }
}

// ------------------------------------------------------------------ folder dialog (SDL calls back on any thread)
// files NULL: the dialog didn't open (SDL_GetError says why). On Linux SDL's dialog is the desktop's file chooser portal
// (xdg-desktop-portal and a backend for the desktop) or else zenity: a desktop with neither got nothing at all, not
// even a log line (issue #4). It's logged and said under the rows now, with the other ways in: typing the path, or
// dropping the folder / package on the window (use_typed_source).
static const char k_pick_failed[] = "The file picker didn't open";
static void picker_failed(void) {
    const char *why = SDL_GetError();
    std::string w = why && *why ? why : "no reason given";
    fprintf(stderr, "[launcher] the file picker didn't open: %s\n", w.c_str());
#if defined(__linux__) && !defined(__ANDROID__)
    set_job(k_pick_failed, true, "Type the path in \"Or type its path\" instead, or drag the folder or package onto this "
            "window. The picker is your desktop's file chooser (xdg-desktop-portal with a backend for your desktop, "
            "such as xdg-desktop-portal-gtk or -kde) or else zenity: installing one brings it back. (" + w + ")");
#else
    set_job(k_pick_failed, true, "Type the path in \"Or type its path\" instead, or drag the folder or package onto this "
            "window. (" + w + ")");
#endif
}
static void picked_source(const std::string &path, const char *how) {
    fprintf(stderr, "[launcher] game files %s: %s\n", how, path.c_str());
    pthread_mutex_lock(&g_lock);
    g_src = path;
    if (g_job == k_pick_failed || g_job_failed) g_job.clear(), g_job_hint.clear(), g_job_failed = false;  // (a new choice)
    pthread_mutex_unlock(&g_lock);
}
static void SDLCALL picked(void *, const char *const *files, int) {
    if (!files) { picker_failed(); return; }
    if (!files[0]) { fprintf(stderr, "[launcher] the file picker closed with nothing chosen\n"); return; }
    picked_source(files[0], "chosen in the file picker");
}

// A path typed in (the "Or type its path" row) or dropped on the window: the game files folder or a .nup package.
// Spaces and quotes around it, a file:// in front (with %20 and the like) and a leading ~ are taken off. False, with
// the reason under the rows, when nothing usable is there.
static void trim_spaces(std::string &p) {
    while (!p.empty() && isspace((unsigned char)p.back())) p.pop_back();
    size_t a = 0;
    while (a < p.size() && isspace((unsigned char)p[a])) a++;
    p.erase(0, a);
}
static bool use_typed_source(std::string p, const char *how) {
    trim_spaces(p);
    if (p.size() >= 2 && (p[0] == '"' || p[0] == '\'') && p.back() == p[0]) p = p.substr(1, p.size() - 2);
    if (p.rfind("file://", 0) == 0) {
        std::string d;
        for (size_t i = 7; i < p.size(); i++) {
            if (p[i] == '%' && i + 2 < p.size() && isxdigit((unsigned char)p[i + 1]) && isxdigit((unsigned char)p[i + 2]))
                d += (char)strtol(p.substr(i + 1, 2).c_str(), NULL, 16), i += 2;
            else d += p[i];
        }
        p = d;
#ifdef _WIN32
        if (p.size() > 3 && p[0] == '/' && isalpha((unsigned char)p[1]) && p[2] == ':') p.erase(0, 1);  // (file:///D:/...)
#endif
        trim_spaces(p);
    }
    if (!p.empty() && p[0] == '~' && (p.size() == 1 || p[1] == '/' || p[1] == '\\')) {
        const char *home = getenv("HOME");
#ifdef _WIN32
        if (!home || !*home) home = getenv("USERPROFILE");
#endif
        if (home && *home) p = home + p.substr(1);
    }
    while (p.size() > 1 && (p.back() == '/' || p.back() == '\\') && !(p.size() == 3 && p[1] == ':')) p.pop_back();
    if (p.empty()) return false;
    pthread_mutex_lock(&g_lock);
    bool busy = g_busy;
    pthread_mutex_unlock(&g_lock);
    if (busy) return false;
    if (!is_dir(p) && !(file_exists(p) && nup_is_package(p.c_str()))) {
        bool there = file_exists(p);
        fprintf(stderr, "[launcher] game files %s: %s - %s\n", how, p.c_str(), there ? "not a folder or a .nup package" : "nothing there");
        set_job(there ? "That's not a folder or a .nup package" : "Nothing is at that path", true, p);
        return false;
    }
    picked_source(p, how);
    return true;
}

// ------------------------------------------------------------------ the fade
// The start screen comes up out of black, and goes back to it on the way into a game
#define FADE_IN_S 0.7
#define FADE_OUT_S 0.45
static double g_fade_t0 = -1;    // the start screen's first frame (seconds)
static double g_close_t0 = -1;   // a game picked: the fade out, then the game
static bool g_fade_instant;      // (tests, autoplay: no fading in or out)

static float smooth01(float x) { x = x < 0 ? 0 : x > 1 ? 1 : x; return x * x * (3 - 2 * x); }

static float fade_open(void) {  // how far it has come in, now: 0 black - 1 all there
    if (g_fade_instant) return 1;
    double now = SDL_GetTicksNS() / 1e9;
    if (g_fade_t0 < 0) g_fade_t0 = now;
    float o = smooth01((float)((now - g_fade_t0) / FADE_IN_S));
    if (g_close_t0 >= 0) o = fminf(o, 1 - smooth01((float)((now - g_close_t0) / FADE_OUT_S)));
    return o;
}

// ------------------------------------------------------------------ screen
static ImFont *g_font_title, *g_font_menu, *g_font_small;
enum Page { MAIN, SETTINGS, SETUP };  // SETTINGS: the in-game menu's tabs (runtime/ui/menu.mm)
static int g_refocus = MAIN;  // back on the main page: select the item of the page we came from (controllers)

void menu_tabs_draw(float scale, ImFont *font, ImFont *font_big, bool in_game, void (*prelaunch)(float));  // menu.mm
bool menu_window_header(float scale, ImFont *title_font, const char *title);  // menu.mm: the card, its title, a close X
bool menu_key_event(const SDL_Event *e, void (*emit)(ImGuiKey key, bool down, void *ctx), void *ctx);  // menu.mm
void menu_tabs_focus(bool first_tab);
extern int g_tab_request_ext;
extern "C" void menu_apply_window_requests(void *sdl_window);
extern "C" int g_start_screen;  // runtime/hle/game.c: the start screen is up (no game loaded: don't read its memory)

// The first PLAY ever (settings.menu_tip_seen): a note on opening the Spaceship menu in game (it isn't obvious),
// OK starts the game. Returns true once OK is pressed. (LAS Recomp asked "authentic 16:9 or unlocked?" first; the
// Aspect ratio setting only matters on windows wider than 16:9, so that isn't asked.)
static bool g_tip_test;  // (LARECOMP_LAUNCHER_SHOT=<frame>:tip)
static bool g_update_test;  // (LARECOMP_LAUNCHER_SHOT=<frame>:update)
static bool menu_tip(float s) {
    bool go = false;
    ImVec2 ds = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos(ImVec2(ds.x * 0.5f, ds.y * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(fminf(ds.x * 0.8f, 760 * s), 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(36 * s, 28 * s));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 16 * s);
    ImGui::PushStyleColor(ImGuiCol_PopupBg, theme::panel);
    bool open = ImGui::BeginPopupModal("##menutip", NULL, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                       ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    if (open) {
        ImGui::SetWindowFontScale(1.25f);
        // both sticks pressed in first (Steam keeps the home button for its overlay), then the home button
        static const char *const home[] = {"Home button", "Xbox button", "PlayStation button"};  // (bind_label_family)
        static const char *const sticks[] = {"both sticks pressed in", "LS + RS pressed in", "L3 + R3"};
        ImGui::PushTextWrapPos(0);
        ImGui::TextUnformatted("Spaceship has its own menu: picture, sound, controls, mods and more.");
        ImGui::Spacing();
        int fam = bind_label_family() % 3;
        ImGui::Text("Open it in game with F1, or on a controller with %s (or the %s).", sticks[fam], home[fam]);
        ImGui::PopTextWrapPos();
        ImGui::Dummy(ImVec2(0, 14 * s));
        ImGui::SetCursorPosX((ImGui::GetWindowWidth() - 180 * s) * 0.5f);
        ImGui::SetItemDefaultFocus();
        if (ImGui::Button("OK", ImVec2(180 * s, 44 * s)) || ImGui::IsKeyPressed(ImGuiKey_Enter) ||
            ImGui::IsKeyPressed(ImGuiKey_GamepadFaceDown)) {
            g_settings.menu_tip_seen = true;
            settings_save();
            ImGui::CloseCurrentPopup();
            go = true;
        }
        ImGui::EndPopup();
    }
    return go;
}

// The start screen's UPDATE item (issue #36, runtime/update.c): what's new, then Update now (installed here, then
// restarted) or, where this copy can't install it, the release page
static void update_popup(float s) {
    ImVec2 ds = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos(ImVec2(ds.x * 0.5f, ds.y * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(fminf(ds.x * 0.85f, 900 * s), 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(36 * s, 28 * s));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 16 * s);
    ImGui::PushStyleColor(ImGuiCol_PopupBg, theme::panel);
    bool open = ImGui::BeginPopupModal("##update", NULL, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                       ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    if (!open) return;
    UpdateInfo u;
    char msg[300];
    int st = update_state(&u, NULL, msg, sizeof msg);
    ImGui::SetWindowFontScale(1.15f);
    ImGui::PushFont(g_font_menu);
    ImGui::TextColored(theme::heading, "Spaceship %s", u.tag[0] == 'v' ? u.tag + 1 : u.tag);
    ImGui::PopFont();
    ImGui::PushTextWrapPos(0);
    if (u.name[0]) ImGui::TextUnformatted(u.name);
    ImGui::Spacing();
    if (st == UPD_FAILED) {
        ImGui::TextColored(theme::warn, "%s", msg);
        ImGui::TextDisabled("Spaceship is as it was. The release page has the download.");
    } else {
        for (int i = 0; i < u.nnews; i++) ImGui::BulletText("%s", u.news[i]);
        ImGui::Spacing();
        ImGui::TextDisabled(u.installs ? "Your game files, saves and settings stay. Spaceship restarts by itself."
                                       : "Download it from the release page (this copy can't update itself).");
    }
    ImGui::PopTextWrapPos();
    ImGui::Dummy(ImVec2(0, 14 * s));
    float bw = 260 * s, bh = 44 * s;
    if (st == UPD_AVAILABLE && u.installs) {
        ImGui::SetItemDefaultFocus();
        if (ImGui::Button("Update now", ImVec2(bw, bh))) update_install_start(), ImGui::CloseCurrentPopup();
        ImGui::SameLine();
    }
    if (ImGui::Button(u.installs && st != UPD_FAILED ? "Release notes" : "Open the release page", ImVec2(bw, bh)))
        SDL_OpenURL(u.page);
    ImGui::SameLine();
    if (ImGui::Button("Not now", ImVec2(bw * 0.7f, bh)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false) ||
        ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false))
        ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

// A pill of glass with a word on it: the row along the bottom. w: pill_w's width for it.
static float pill_w(const char *label, float size) { return g_font_menu->CalcTextSizeA(size, FLT_MAX, 0, label).x + size * 1.9f; }
static bool pill_item(const char *label, ImVec2 at, float w, float size, float s, bool focus) {
    float h = size * 1.75f;
    ImGui::SetCursorScreenPos(at);
    ImGui::PushID(label);
    if (focus) ImGui::SetKeyboardFocusHere();
    // (EnableNav: otherwise an InvisibleButton can't be reached with the d-pad / arrow keys - ImGui 1.91)
    ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));  // (the pill lights up, no box)
    bool clicked = ImGui::InvisibleButton("##pill", ImVec2(w, h), ImGuiButtonFlags_EnableNav);
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered() && (ImGui::GetIO().MouseDelta.x != 0 || ImGui::GetIO().MouseDelta.y != 0) && !ImGui::IsItemFocused())
        ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());  // (one thing lit at a time)
    bool hot = ImGui::IsItemFocused();
    ImGui::PopID();
    float *lit = ImGui::GetStateStorage()->GetFloatRef(ImGui::GetID(label), 0);
    *lit += ((hot ? 1.0f : 0.0f) - *lit) * fminf(1, ImGui::GetIO().DeltaTime * 14);
    float grow = 3 * s * *lit;
    ImVec2 a(at.x - grow, at.y - grow * 0.5f), b(at.x + w + grow, at.y + h + grow * 0.5f);
    ImDrawList *dl = ImGui::GetWindowDrawList();
    spaceship::glass_pill(dl, a, b, *lit, s);
    ImVec2 tsz = g_font_menu->CalcTextSizeA(size, FLT_MAX, 0, label);
    spaceship::glass_text(dl, g_font_menu, size, ImVec2((a.x + b.x - tsz.x) * 0.5f, (a.y + b.y - tsz.y) * 0.5f), label, *lit);
    return clicked;
}

// A game's bubble (spaceship_ui.h) with its name and what it needs under it. Returns true when it's chosen; *hot: the
// cursor or the mouse is on it.
static bool game_item(int i, ImVec2 c, float r, float s, bool focus, bool busy, bool *hot) {
    ImGui::SetCursorScreenPos(ImVec2(c.x - r * 1.25f, c.y - r));
    ImGui::PushID(i);
    if (focus) ImGui::SetKeyboardFocusHere();
    ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));
    bool clicked = ImGui::InvisibleButton("##game", ImVec2(r * 2.5f, r * 2 + 78 * s), ImGuiButtonFlags_EnableNav);
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered() && (ImGui::GetIO().MouseDelta.x != 0 || ImGui::GetIO().MouseDelta.y != 0) && !ImGui::IsItemFocused())
        ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
    *hot = ImGui::IsItemFocused();
    ImGui::PopID();
    static float lit[TITLE_COUNT];  // (the picked one stays half lit while the cursor is on the row below)
    float want = i == title_index() ? *hot ? 1.0f : 0.5f : 0.0f;
    lit[i] += (want - lit[i]) * fminf(1, ImGui::GetIO().DeltaTime * 11);
    ImDrawList *dl = ImGui::GetWindowDrawList();
    spaceship::Stage stage = title_stage(i);
    spaceship::bubble(dl, c, r, i, stage, lit[i]);
    float ns = 31 * s * (1 + 0.06f * lit[i]), y = c.y + r * 1.17f, a = 0.72f + 0.28f * lit[i];
    ImVec2 nz = g_font_menu->CalcTextSizeA(ns, FLT_MAX, 0, k_titles[i].port);
    spaceship::glass_text(dl, g_font_menu, ns, ImVec2(c.x - nz.x * 0.5f, y), k_titles[i].port, lit[i] * 0.9f, a);
    // ready: the game's own name. Else what's missing.
    std::string sub = k_titles[i].name;
    if (busy) sub = "Setting up...";
    else if (stage == spaceship::BUD) sub += ": press to update";
    else if (g_state[i] == FILES_INCOMPLETE) sub += ": files missing";
    else if (stage == spaceship::LEAF) sub = "Add your " + sub + " files";
    float ss = 18.5f * s;
    ImVec2 sz = g_font_small->CalcTextSizeA(ss, FLT_MAX, 0, sub.c_str());
    ImVec2 sp(c.x - sz.x * 0.5f, y + nz.y * 0.86f);
    const ImVec4 &col = stage == spaceship::FLOWER && !busy ? theme::text_dim : theme::warn;
    for (float d : {1.2f, 2.2f}) dl->AddText(g_font_small, ss, ImVec2(sp.x + d * s * 0.6f, sp.y + d * s), IM_COL32(0, 6, 10, 150), sub.c_str());
    dl->AddText(g_font_small, ss, sp, theme::u32(col, a), sub.c_str());
    return clicked;
}

// Controllers, as in the in-game menu (runtime/ui/menu.mm): read straight from SDL; A confirms, B goes back (the face
// buttons as the Face buttons setting has them: bind_face_label); d-pad / left stick move.
// (ImGui's own SDL gamepad handling is switched off: it used the Xbox layout and, per the user, didn't work on the
// start screen.)
static ImGuiKey launcher_pad_key(SDL_JoystickID which, Uint8 b) {
    switch (bind_face_label(which, b)) {
    case BIND_A: return ImGuiKey_GamepadFaceDown;   // activate
    case BIND_B: return ImGuiKey_GamepadFaceRight;  // back
    case BIND_X: return ImGuiKey_GamepadFaceUp;
    case BIND_Y: return ImGuiKey_GamepadR3;  // (not FaceLeft: ImGui's window-switching key - menu.mm key_from_pad)
    default: break;
    }
    switch (b) {
    case SDL_GAMEPAD_BUTTON_DPAD_UP: return ImGuiKey_GamepadDpadUp;
    case SDL_GAMEPAD_BUTTON_DPAD_DOWN: return ImGuiKey_GamepadDpadDown;
    case SDL_GAMEPAD_BUTTON_DPAD_LEFT: return ImGuiKey_GamepadDpadLeft;
    case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: return ImGuiKey_GamepadDpadRight;
    case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: return ImGuiKey_GamepadL1;
    case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: return ImGuiKey_GamepadR1;
    case SDL_GAMEPAD_BUTTON_START: return ImGuiKey_GamepadStart;
    case SDL_GAMEPAD_BUTTON_BACK: return ImGuiKey_GamepadBack;
    default: return ImGuiKey_None;
    }
}

static void launcher_pad_open_all(void) {
    int n = 0;
    SDL_JoystickID *ids = SDL_GetGamepads(&n);
    for (int i = 0; ids && i < n; i++) SDL_OpenGamepad(ids[i]);
    SDL_free(ids);
}

// true when the event was a controller event (handled here)
static bool launcher_pad_event(const SDL_Event &e) {
    ImGuiIO &io = ImGui::GetIO();
    switch (e.type) {
    case SDL_EVENT_GAMEPAD_ADDED:
        SDL_OpenGamepad(e.gdevice.which);
        io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
        return true;
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN: case SDL_EVENT_GAMEPAD_BUTTON_UP: {
        ImGuiKey k = launcher_pad_key(e.gbutton.which, e.gbutton.button);
        if (k != ImGuiKey_None) io.AddKeyEvent(k, e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN);
        return true;
    }
    case SDL_EVENT_GAMEPAD_AXIS_MOTION: {
        float v = e.gaxis.value / 32767.0f;
        // the left stick also works as the d-pad (ImGui moves between items with the d-pad only; the stick scrolls):
        // pressed past half way, released under 0.3
        if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX || e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTY) {
            static bool held[4];  // left, right, up, down
            bool x = e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX;
            int neg = x ? 0 : 2, pos = neg + 1;
            const ImGuiKey keys[4] = {ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadDpadUp,
                                      ImGuiKey_GamepadDpadDown};
            for (int i : {neg, pos}) {
                float m = i == neg ? -v : v;
                bool now = held[i] ? m > 0.3f : m > 0.5f;
                if (now != held[i]) { held[i] = now; io.AddKeyEvent(keys[i], now); }
            }
        }
        if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX) {
            io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickLeft, v < -0.3f, v < -0.3f ? -v : 0);
            io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickRight, v > 0.3f, v > 0.3f ? v : 0);
        } else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTY) {
            io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickUp, v < -0.3f, v < -0.3f ? -v : 0);
            io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickDown, v > 0.3f, v > 0.3f ? v : 0);
        }
        return true;
    }
    default: return false;
    }
}

// Returns when PLAY is chosen; QUIT exits.
// Settings' first tab, on the start screen only: the extracted game files (size, delete) and the user's own Switch
// fonts (import / back to the substitute)
// Open a folder in Finder / Explorer (relative paths are in the data root, the working directory)
static void reveal_folder(const std::string &dir) {
    std::string path = dir;
    bool abs = !path.empty() && (path[0] == '/' || path[0] == '\\' || (path.size() > 1 && path[1] == ':'));
    if (!abs) path = std::string(rt_data_root()) + "/" + path;
    std::string url = "file://";
    if (path[0] != '/') url += "/";  // (Windows: file:///C:/...)
    for (char ch : path) {
        if (ch == '\\') ch = '/';
        if (ch == ' ') url += "%20";
        else if (ch == '%') url += "%25";
        else if (ch == '#') url += "%23";
        else url += ch;
    }
    SDL_OpenURL(url.c_str());
}

static SDL_Window *g_launcher_win;
static bool g_files_deleted;  // set here: the start screen goes back to setting the game files up
// Prelaunch, "Saves": where Spaceship's save is, and a save imported from a Switch emulator or a folder
// (runtime/saveimport.c) - the current one moved aside as a backup, listed with the others to go back to.
// LARECOMP_LAUNCHER_SHOT=<frame>:askimport (test): the list; :askimport<n> the question for its n-th; :import<n> that
// one imported, as if Import was chosen.
static std::string g_save_pick;  // (the folder dialog's pick: SDL calls back on any thread - under g_lock)
static void SDLCALL picked_save_folder(void *, const char *const *files, int) {
    if (!files) {  // (didn't open: the log says why - issue #4)
        const char *why = SDL_GetError();
        fprintf(stderr, "[launcher] the save folder picker didn't open: %s\n", why && *why ? why : "no reason given");
        return;
    }
    if (!files[0]) return;
    pthread_mutex_lock(&g_lock);
    g_save_pick = files[0];
    pthread_mutex_unlock(&g_lock);
}

static std::string when(long long t) {  // "Feb 6, 2026, 23:00"
    time_t tt = (time_t)t;
    struct tm *tm = localtime(&tt);
    char b[64];
    if (!tm || !strftime(b, sizeof b, "%b %d, %Y, %H:%M", tm)) return "?";
    if (b[4] == '0') memmove(b + 4, b + 5, strlen(b + 5) + 1);  // (Feb 6, not Feb 06)
    return b;
}

static std::string save_label(const FoundSave &s) {  // "Eden (joe) - Feb 6, 2026, 23:00 - 266 KB"
    std::string l = !strcmp(s.from, "Backup") ? "Your save before an import" : s.from;
    if (s.user[0]) l += std::string(" (") + s.user + ")";
    char sz[32];
    snprintf(sz, sizeof sz, "%.0f KB", s.bytes / 1024.0 < 1 ? 1 : s.bytes / 1024.0);
    return l + " - " + when(s.mtime) + " - " + sz;
}

static bool own_save(void) {  // (Spaceship has a save: what an import moves aside)
    std::string d = std::string(saves_dir()) + "/save_0";
    DIR *dir = opendir(d.c_str());
    bool any = false;
    struct dirent *e;
    while (dir && !any && (e = readdir(dir))) any = e->d_name[0] != '.';
    if (dir) closedir(dir);
    return any;
}

static void saves_section(float sc) {
    static FoundSave found[24], chosen;
    static int nfound;
    static std::string result;
    static bool result_failed, ask, has_own;
    static const char *shot = getenv("LARECOMP_LAUNCHER_SHOT") ? strchr(getenv("LARECOMP_LAUNCHER_SHOT"), ':') : NULL;
    static bool shot_list = shot && !strcmp(shot, ":askimport");
    static int shot_ask = shot && !strncmp(shot, ":askimport", 10) && shot[10] ? atoi(shot + 10) + 1 : 0;
    static int shot_import = shot && !strncmp(shot, ":import", 7) ? atoi(shot + 7) + 1 : 0;
    auto do_import = [&] {
        char backup[1200], msg[600];
        bool ok = saves_import(&chosen, backup, sizeof backup, msg, sizeof msg);
        result = msg, result_failed = !ok;
        if (ok) recomp_saves_retry();  // (save sync, when on: asks the server again - the imported save goes up)
        if (ok && backup[0]) {
            const char *base = strrchr(backup, '/');
            result += std::string(" The save you had is kept (") + (base ? base + 1 : backup) +
                      "): Import a save lists it as \"Your save before an import\".";
        }
    };
    ImGui::PushTextWrapPos(0);
    ImGui::TextDisabled("Spaceship's save is in %s", saves_dir());
    ImGui::PopTextWrapPos();
    if (ImGui::Button("Show save folder")) {
        mkdir("user", 0755), mkdir((std::string("user/") + title_now()->key).c_str(), 0755), mkdir(saves_dir(), 0755);
        reveal_folder(saves_dir());
    }
    ImGui::SameLine();
    if (ImGui::Button("Import a save...") || shot_list || shot_ask || shot_import) {
        nfound = saves_find(found, 24);
        if (shot_ask || shot_import) {  // (test: the n-th found)
            int k = (shot_ask ? shot_ask : shot_import) - 1;
            if (k < nfound) {
                chosen = found[k], has_own = own_save();
                if (shot_import) do_import();
                else ask = true;
            }
        } else {
            ImGui::OpenPopup("##importsave");
        }
        shot_list = false, shot_ask = shot_import = 0;
    }
    {   // a folder picked (Choose a folder): its save, then the question
        pthread_mutex_lock(&g_lock);
        std::string pick = g_save_pick;
        g_save_pick.clear();
        pthread_mutex_unlock(&g_lock);
        if (!pick.empty()) {
            if (saves_from_folder(pick.c_str(), &chosen)) ask = true, has_own = own_save();
            else result = std::string("No ") + title_now()->name + " save in " + pick + ".", result_failed = true;
        }
    }
    if (!result.empty()) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(result_failed ? theme::warn : theme::accent, "%s", result.c_str());
        ImGui::PopTextWrapPos();
    }
    ImVec2 vs = ImGui::GetMainViewport()->Size;
    ImGui::SetNextWindowSizeConstraints(ImVec2(fminf(760 * sc, vs.x * 0.9f), 0), ImVec2(vs.x * 0.9f, vs.y * 0.85f));
    if (ImGui::BeginPopupModal("##importsave", NULL, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar)) {
        ImGui::PushFont(g_font_menu);
        ImGui::TextColored(theme::heading, "Import a save");
        ImGui::PopFont();
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fminf(760 * sc, vs.x * 0.85f));
        if (!nfound)
            ImGui::TextDisabled("No %s saves found in Ryujinx, yuzu, suyu, Sudachi, Citron, Eden or torzu.", title_now()->name);
        else
            ImGui::TextDisabled("%s saves found on this computer, latest first:", title_now()->name);
        ImGui::Spacing();
        for (int i = 0; i < nfound; i++) {
            ImGui::PushID(i);
            if (ImGui::Selectable(save_label(found[i]).c_str())) {
                chosen = found[i], ask = true, has_own = own_save();
                ImGui::CloseCurrentPopup();
            }
            if (i == 0) ImGui::SetItemDefaultFocus();
            if (ImGui::IsItemHovered() || ImGui::IsItemFocused()) ImGui::SetItemTooltip("%s", found[i].dir);
            ImGui::PopID();
        }
        ImGui::Spacing();
        ImGui::TextDisabled("From a Switch (a save backup, such as JKSV's) or a portable emulator: choose its folder.");
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        if (ImGui::Button("Choose a folder...", ImVec2(260 * sc, 0))) {
            SDL_ShowOpenFolderDialog(picked_save_folder, NULL, g_launcher_win, NULL, false);
            ImGui::CloseCurrentPopup();
        }
        if (!nfound) ImGui::SetItemDefaultFocus();
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(220 * sc, 0)) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) ||
            ImGui::IsKeyPressed(ImGuiKey_Escape, false))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (ask) ImGui::OpenPopup("##importask"), ask = false;
    if (ImGui::BeginPopupModal("##importask", NULL, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar)) {
        ImGui::PushFont(g_font_menu);
        ImGui::TextColored(theme::warn, "Import this save?");
        ImGui::PopFont();
        ImGui::Text("%s", save_label(chosen).c_str());
        ImGui::TextDisabled("%s", chosen.dir);
        ImGui::Spacing();
        if (has_own) {
            ImGui::Text("It replaces Spaceship's save - every slot in it.");
            ImGui::TextDisabled("Yours is kept: moved aside, and listed under Import a save to go back to.");
        } else {
            ImGui::Text("Spaceship has no save yet: this becomes it.");
        }
        ImGui::Spacing();
        if (ImGui::Button("Import", ImVec2(220 * sc, 0))) {
            do_import();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        ImGui::SetItemDefaultFocus();
        if (ImGui::Button("Cancel", ImVec2(220 * sc, 0)) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) ||
            ImGui::IsKeyPressed(ImGuiKey_Escape, false))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

// Save sync (runtime/save_sync.c; nothing of it shows unless it's on - user/save_server.json): the save server's latest
// answer, under Settings > Prelaunch. When this device's save and the server's both changed, the main page asks which
// to keep as well (sync_popup); each answer asks first, as Delete game files does.
static const char *sync_word(const RecompSavesStatus &st) {  // (the main page's status line)
    switch (st.phase) {
    case RECOMP_SAVES_CHECKING: return "asking the server...";
    case RECOMP_SAVES_SYNCED: return "up to date";
    case RECOMP_SAVES_UPLOADING: return "uploading...";
    case RECOMP_SAVES_DOWNLOADING: return "downloading the server's save...";
    case RECOMP_SAVES_CONFLICT: return "two different saves - choose one";
    case RECOMP_SAVES_OFFLINE: return "the server isn't reachable";
    default: return "failed (Settings > Prelaunch)";
    }
}

static void sync_sides(const RecompSavesStatus &st) {  // a conflict's two saves
    ImGui::PushTextWrapPos(0);
    ImGui::TextColored(theme::warn, "%s", st.text);
    ImGui::Text("This device's save: last changed %s", st.local_when[0] ? st.local_when : "(unknown)");
    ImGui::Text("The server's save: from %s at %s%s%s", st.server_device[0] ? st.server_device : "another device",
                st.server_when, st.server_note[0] ? ", in " : "", st.server_note);
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
}

static int g_sync_ask;  // the answer being asked about: 1 keep this device's save, 2 use the server's
static void sync_answers(float sc) {
    if (ImGui::Button("Keep this device's save")) g_sync_ask = 1, ImGui::OpenPopup("##syncask");
    ImGui::SameLine();
    if (ImGui::Button("Use the server's save")) g_sync_ask = 2, ImGui::OpenPopup("##syncask");
    if (ImGui::BeginPopupModal("##syncask", NULL, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar)) {
        bool keep = g_sync_ask == 1;
        ImGui::PushFont(g_font_menu);
        ImGui::TextColored(theme::warn, "%s", keep ? "Keep this device's save?" : "Use the server's save?");
        ImGui::PopFont();
        ImGui::TextUnformatted(keep ? "It goes up to the server, and your other devices get it at their next start."
                                    : "It replaces this device's save before the game starts.");
        ImGui::TextDisabled("%s", keep ? "The server keeps the other save in its history."
                                       : "This device's save is kept as a copy in user/save-sync/backups.");
        ImGui::Spacing();
        if (ImGui::Button(keep ? "Keep this device's" : "Use the server's", ImVec2(300 * sc, 0))) {
            if (keep) recomp_saves_keep_local();
            else recomp_saves_use_server();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        bool cancel = ImGui::Button("Cancel", ImVec2(220 * sc, 0));
        ImGui::SetItemDefaultFocus();  // (Cancel: a second A press decides nothing)
        if (cancel || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) || ImGui::IsKeyPressed(ImGuiKey_Escape, false))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

static void sync_section(float sc) {  // Settings > Prelaunch
    RecompSavesStatus st;
    recomp_saves_status(&st);
    if (st.phase == RECOMP_SAVES_CONFLICT) {
        sync_sides(st);
        sync_answers(sc);
        return;
    }
    bool down = st.phase == RECOMP_SAVES_OFFLINE || st.phase == RECOMP_SAVES_FAILED;
    ImGui::PushTextWrapPos(0);
    ImGui::TextColored(down ? theme::warn : theme::text_dim, "%s", st.text);
    ImGui::PopTextWrapPos();
    if (down && recomp_saves_active() && ImGui::Button("Try again")) recomp_saves_retry();  // (not for an unreadable save_server.json)
}

// The main page: the server's answer is that both saves changed - which to keep, before PLAY (asked once for each
// newest save of the server's; Decide later leaves it in Settings > Prelaunch)
static bool g_sync_closed;
static void sync_popup(float s) {
    RecompSavesStatus st;
    recomp_saves_status(&st);
    static int asked_rev = -1;
    if (st.phase == RECOMP_SAVES_CONFLICT && !st.booted && st.server_rev != asked_rev &&
        !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) {
        asked_rev = st.server_rev;
        ImGui::OpenPopup("##syncconflict");
    }
    ImVec2 ds = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos(ImVec2(ds.x * 0.5f, ds.y * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(fminf(ds.x * 0.85f, 900 * s), 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(36 * s, 28 * s));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 16 * s);
    ImGui::PushStyleColor(ImGuiCol_PopupBg, theme::panel);
    bool open = ImGui::BeginPopupModal("##syncconflict", NULL, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                       ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    if (!open) return;
    bool asking = ImGui::IsPopupOpen("##syncask");  // (B / Esc is that question's: Cancel)
    ImGui::SetWindowFontScale(1.15f);
    ImGui::PushFont(g_font_menu);
    ImGui::TextColored(theme::heading, "Save sync: which save?");
    ImGui::PopFont();
    sync_sides(st);
    sync_answers(s);
    ImGui::SameLine();
    bool later = ImGui::Button("Decide later");
    ImGui::SetItemDefaultFocus();  // (a stray A press decides nothing)
    if (later || st.phase != RECOMP_SAVES_CONFLICT ||
        (!asking && (ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) || ImGui::IsKeyPressed(ImGuiKey_Escape, false))))
        ImGui::CloseCurrentPopup(), g_sync_closed = true;  // (the controller's cursor back on PLAY)
    ImGui::PushTextWrapPos(0);
    ImGui::TextDisabled("Decide later: PLAY uses this device's save, and nothing goes up to the server until you choose "
                        "(Settings > Prelaunch > Save sync).");
    ImGui::PopTextWrapPos();
    ImGui::EndPopup();
}

static void prelaunch_tab(float sc) {
    auto heading = [&](const char *t) {
        ImGui::PushFont(g_font_menu);
        ImGui::TextColored(theme::heading, "%s", t);
        ImGui::PopFont();
        ImGui::Separator();
        ImGui::Spacing();
    };
    heading((std::string(title_now()->port) + ": game files").c_str());  // (the game picked on the main page)
    static double gb = -1;
    static int gb_of = -1;
    if (gb < 0 || gb_of != title_index()) gb = rt_game_files_size(g_root.c_str()) / 1e9, gb_of = title_index();
#ifdef _WIN32
    if (ImGui::Button("Show in Explorer")) reveal_folder(g_root);
#elif defined(__linux__)
    if (ImGui::Button("Open folder")) reveal_folder(g_root);
#else
    if (ImGui::Button("Show in Finder")) reveal_folder(g_root);
#endif
    ImGui::SameLine();
    static bool shot_del = getenv("LARECOMP_LAUNCHER_SHOT") && strstr(getenv("LARECOMP_LAUNCHER_SHOT"), ":askdelete");
    if (ImGui::Button("Delete game files") || shot_del) ImGui::OpenPopup("##delfiles"), shot_del = false;  // (test: :askdelete)
    if (ImGui::BeginPopupModal("##delfiles", NULL, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar)) {
        ImGui::PushFont(g_font_menu);
        ImGui::TextColored(theme::warn, "Are you sure?");
        ImGui::PopFont();
        ImGui::Text("This deletes Spaceship's copy of the game files (%.1f GB).", gb);
        ImGui::TextDisabled("Saves and settings are kept. Your own game files aren't touched.");
        if (rt_dev_mode()) {  // (a source checkout: the files are the project's own extracted/)
            bool abs = !g_root.empty() && (g_root[0] == '/' || (g_root.size() > 1 && g_root[1] == ':'));
            std::string where = abs ? g_root : std::string(rt_data_root()) + "/" + g_root;
            ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "Dev checkout: this is %s", where.c_str());
        }
        ImGui::Spacing();
        if (ImGui::Button("Delete", ImVec2(220 * sc, 0))) {
            bool ok = rt_remove_game_files(g_root.c_str());  // (runtime/paths.c: only what the extraction made)
            set_job(ok ? "Game files deleted." : "Could not delete the game files (not in Spaceship's data folder?).", !ok);
            g_files_deleted = true, gb = -1;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        ImGui::SetItemDefaultFocus();
        if (ImGui::Button("Cancel", ImVec2(220 * sc, 0)) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) ||
            ImGui::IsKeyPressed(ImGuiKey_Escape, false))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    {
        bool on = g_settings.setup_all_cores;
        if (ImGui::Checkbox("Use all processor cores to set up", &on)) g_settings.setup_all_cores = on, settings_save();
        ImGui::TextDisabled("Setup finishes sooner. Turn it off if setup fails, or your PC freezes or restarts during it.");
    }
    ImGui::Spacing();
    ImGui::Spacing();
    heading((std::string(title_now()->port) + ": saves").c_str());
    saves_section(sc);
    ImGui::Spacing();
    ImGui::Spacing();
    {
        RecompSavesStatus st;
        recomp_saves_status(&st);
        if (st.phase != RECOMP_SAVES_OFF) {
            heading("Save sync");
            sync_section(sc);
            ImGui::Spacing();
            ImGui::Spacing();
        }
    }
    heading("Updates");  // (runtime/update.c)
    {
        UpdateInfo u;
        char msg[300];
        int st = update_state(&u, NULL, msg, sizeof msg);
        bool on = g_settings.check_updates;
        if (ImGui::Checkbox("Check for updates when Spaceship starts", &on)) {
            g_settings.check_updates = on;
            settings_save();
            if (on) update_check_start(false);
        }
        ImGui::TextDisabled("Asks GitHub for the latest release; nothing else is sent.");
        ImGui::PushTextWrapPos(0);
        if (st == UPD_CHECKING) ImGui::Text("Checking...");
        else if (st == UPD_AVAILABLE) ImGui::TextColored(theme::accent, "%s is out: %s", tag_label(u.tag).c_str(), u.name);
        else if (st == UPD_NONE && u.tag[0]) ImGui::Text("Spaceship is up to date (the latest is %s).", tag_label(u.tag).c_str());
        else if (st == UPD_FAILED) ImGui::TextColored(theme::warn, "%s", msg);
        ImGui::PopTextWrapPos();
        if (st != UPD_CHECKING && st != UPD_DOWNLOADING && st != UPD_INSTALLING) {
            if (ImGui::Button("Check now")) update_check_start(true);
            if (st == UPD_AVAILABLE) {
                ImGui::SameLine();
                if (ImGui::Button(u.installs ? "Update now" : "Open the download page")) {
                    if (u.installs) update_install_start();
                    else SDL_OpenURL(u.page);
                }
            }
        }
    }
    ImGui::Spacing();
    ImGui::Spacing();
    heading("About");
    ImGui::PushTextWrapPos(0);
    ImGui::Text("Spaceship %s - Pikmin 1, Pikmin 2 and Pikmin 3 Deluxe, recompiled to run natively on this computer.",
                &LARECOMP_VERSION[1]);
    ImGui::TextDisabled("Built from your own copies of the games (Nintendo Switch: 1 and 2 v1.1.0, 3 Deluxe v1.1.3); "
                        "nothing of the games is included.");
    ImGui::PopTextWrapPos();
}

// Everything dimmed, a panel in front: a title, a progress bar (f: 0..1), a line under it and notes under that
static void progress_panel(ImVec2 ds, float sc, const char *title, const char *line, const char *const *notes, int nnotes,
                           float f) {
    ImDrawList *fg = ImGui::GetForegroundDrawList();
    ImVec2 o = ImGui::GetMainViewport()->Pos;
    fg->AddRectFilled(o, ImVec2(o.x + ds.x, o.y + ds.y), IM_COL32(0, 0, 0, 170));
    float tfs = g_font_menu->FontSize * 0.75f, sfs = g_font_small->FontSize * 0.85f;
    ImVec2 ts = g_font_menu->CalcTextSizeA(tfs, FLT_MAX, 0, title);
    float line_h = g_font_small->CalcTextSizeA(sfs, FLT_MAX, 0, "A").y;
    float pw = fminf(ds.x * 0.6f, 900 * sc), bar_y = 36 * sc + ts.y + 30 * sc;
    for (int i = 0; i < nnotes; i++)  // (wide enough for its text, within the window)
        pw = fmaxf(pw, g_font_small->CalcTextSizeA(sfs, FLT_MAX, 0, notes[i]).x + 96 * sc);
    pw = fminf(fmaxf(pw, ts.x + 96 * sc), ds.x - 32 * sc);
    float ph = bar_y + 24 * sc + 26 * sc + line_h + (nnotes ? 14 * sc + nnotes * line_h : 0) + 40 * sc;
    ImVec2 a(o.x + (ds.x - pw) * 0.5f, o.y + (ds.y - ph) * 0.5f), b(a.x + pw, a.y + ph);
    fg->AddRectFilled(a, b, theme::u32(theme::panel, 0.98f), 14 * sc);
    fg->AddRect(a, b, theme::u32(theme::accent, 0.55f), 14 * sc, 0, 1.5f * sc);
    fg->AddText(g_font_menu, tfs, ImVec2((a.x + b.x - ts.x) * 0.5f, a.y + 36 * sc), theme::u32(theme::heading), title);
    ImVec2 ba(a.x + 48 * sc, a.y + bar_y), bb(b.x - 48 * sc, a.y + bar_y + 24 * sc);
    fg->AddRectFilled(ba, bb, IM_COL32(255, 255, 255, 25), 12 * sc);
    if (f > 0) fg->AddRectFilled(ba, ImVec2(ba.x + (bb.x - ba.x) * fminf(f, 1), bb.y), theme::u32(theme::accent), 12 * sc);
    ImVec2 ls = g_font_small->CalcTextSizeA(sfs, FLT_MAX, 0, line);
    fg->AddText(g_font_small, sfs, ImVec2((a.x + b.x - ls.x) * 0.5f, bb.y + 26 * sc), theme::u32(theme::text), line);
    for (int i = 0; i < nnotes; i++) {
        ImVec2 ns = g_font_small->CalcTextSizeA(sfs, FLT_MAX, 0, notes[i]);
        fg->AddText(g_font_small, sfs, ImVec2((a.x + b.x - ns.x) * 0.5f, bb.y + 26 * sc + (i + 1) * line_h + 14 * sc),
                    theme::u32(theme::text_dim), notes[i]);
    }
}

extern "C" void launcher_run(const char *root) {
    (void)root;  // (the game's folder: the one picked here - title_root)
    { extern void settings_load(void); settings_load(); }
    const bool asked = title_given();  // (--title / LARECOMP_TITLE: that one, set up or not)
    if (!asked) title_set(g_settings.last_title);  // (none asked for: the one played last)
    g_root = title_root(title_index());
    auto status = []() -> std::string & { return g_state[title_index()]; };  // (the picked game's: "" ready)
    g_start_screen = 1;
    find_earlier_copy();
    if (!g_earlier.empty()) rt_copy_saves(g_earlier.c_str(), true);  // (before the window reads the settings)
    ui_window_init();
    SDL_Window *win = ui_window();
    g_launcher_win = win;

    IMGUI_CHECKVERSION();
    ImGuiContext *prev_ctx = ImGui::GetCurrentContext();  // the in-game menu's, when back here after a reboot
    ImGuiContext *ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(ctx);
    ImGuiIO &io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.IniFilename = NULL;
    // fonts belong to this context: back here via "Quit to Start Screen" (in-place reboot) the previous run's are gone with
    // its context, so load them again (a stale pointer here aborted in PushFont - user, 0.1 RC)
    g_font_small = g_font_menu = g_font_title = NULL;
    // Baloo 2 SemiBold (OFL, shipped: third_party/fonts/Baloo2) - rounded, game-like; it runs small, hence the sizes
    char baloo[1024];
    std::string own = rt_resource("Baloo2-SemiBold.ttf", "third_party/fonts/Baloo2/Baloo2-SemiBold.ttf", baloo, sizeof baloo) ? baloo : "";
    const char *fonts[] = {getenv("LARECOMP_LAUNCHER_FONT") ? getenv("LARECOMP_LAUNCHER_FONT") : "",  // (test)
                           own.c_str(), "/System/Library/Fonts/Avenir Next.ttc",
                           "/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/segoeui.ttf"};
    static const ImWchar ranges[] = {0x20, 0xFF, 0x2039, 0x203A, 0x2192, 0x2192, 0x2713, 0x2713, 0x25B8, 0x25B8, 0};  // + ‹ › → ✓ ▸
    for (const char *p : fonts) {
        if (g_font_menu || !*p || !file_exists(p)) continue;
        bool b2 = p == own.c_str() || getenv("LARECOMP_LAUNCHER_FONT");
        g_font_small = io.Fonts->AddFontFromFileTTF(p, 30 * (b2 ? 1.75f : 1), NULL, ranges);
        g_font_menu = io.Fonts->AddFontFromFileTTF(p, 52 * (b2 ? 1.85f : 1), NULL, ranges);
        g_font_title = io.Fonts->AddFontFromFileTTF(p, 92 * (b2 ? 2.3f : 1), NULL, ranges);
    }
    if (!g_font_menu) g_font_small = g_font_menu = g_font_title = io.Fonts->AddFontDefault();
    ImGuiStyle &st = ImGui::GetStyle();
    theme::apply(st);  // (theme.h: buttons, popups, their dimming)
    st.Colors[ImGuiCol_Header] = ImVec4(0, 0, 0, 0);
    st.Colors[ImGuiCol_HeaderHovered] = ImVec4(1, 1, 1, 0.08f);
    st.Colors[ImGuiCol_HeaderActive] = ImVec4(1, 1, 1, 0.14f);
    st.Colors[ImGuiCol_NavCursor] = theme::accent;
    st.FrameRounding = st.WindowRounding = 10;
    ImGui_ImplSDL3_InitForVulkan(win);
    vk_imgui_backend_init();
    ImGui_ImplSDL3_SetGamepadMode(ImGui_ImplSDL3_GamepadMode_Manual, NULL, 0);  // (controllers: launcher_pad_event)
    launcher_pad_open_all();
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    spaceship::start();

    update_cleanup();               // (an update's old program files: runtime/update.c)
    // a newer release: the UPDATE item (not in screenshot tests, unless they pretend an older version)
    if (!getenv("LARECOMP_LAUNCHER_SHOT") || getenv("LARECOMP_UPDATE_FROM")) update_check_start(false);
    // an older version's game data image: the game reads the romfs/ folder itself now - 6.8 GB back (issues #11, #15)
    if (check_copied_files(g_root).empty() && file_exists(g_root + "/romfs.bin") &&
        rt_remove_game_file(g_root.c_str(), "romfs.bin"))
        fprintf(stderr, "[launcher] removed the old game data image (romfs.bin)\n");
    bool was_package = remove_package_setup();
    check_titles();
    // the one played last has no game files here (never added, or deleted) while another of this program's games is
    // set up: that one, so the start screen opens on a game that plays (not when an earlier copy's files are coming)
    if (!asked && g_earlier.empty() && title_stage(title_index()) == spaceship::LEAF)
        for (int i = 0; i < TITLE_COUNT; i++)
            if (title_in_package(i) && title_stage(i) != spaceship::LEAF) {
                fprintf(stderr, "[launcher] %s isn't set up: %s picked instead\n", k_titles[title_index()].name, k_titles[i].name);
                pick_title(i);
                break;
            }
    g_fade_t0 = g_close_t0 = -1;
    for (int i = 0; i < TITLE_COUNT; i++)
        if (title_in_package(i) && g_has_files[i]) spaceship::load_ground(i), rt_note_copy();
    Page page = MAIN;
    if (was_package && !status().empty())
        set_job("Game packages can't be used anymore", true, "Spaceship takes the game's extracted exefs and romfs "
                "folders now: choose the folder that holds them, then Set up. Your saves and settings stay.");
    if (status() == FILES_INCOMPLETE) set_failure(FAIL_MISSING, g_short[title_index()]);  // (not set up by itself: it'd fail the same)
    // the last setup on all processor cores was cut short (build_game_code's mark, kept until a setup starts again):
    // said, and not set up by itself again (a PC that restarted under full load would restart again)
    bool cut_short = file_exists(ALL_CORES_MARK);
    if (cut_short && status().empty()) remove_all_cores_mark(), cut_short = false;  // (set up since: stale)
    if (cut_short) {
        fprintf(stderr, "[launcher] the last setup, on all processor cores, didn't finish: not started again by itself\n");
        set_failure(FAIL_CUT_SHORT);
    }
    bool play = false;
    // LARECOMP_LAUNCHER_SHOT=<frame>[:<page>] (test): save build/launcher.png at that frame and exit; page: settings[:<tab>] / askdelete / setup
    long shot_at = getenv("LARECOMP_LAUNCHER_SHOT") ? atol(getenv("LARECOMP_LAUNCHER_SHOT")) : 0, frame = 0;
    if (shot_at) {
        const char *pg = strchr(getenv("LARECOMP_LAUNCHER_SHOT"), ':');
        if (pg && (!strncmp(pg + 1, "settings", 8) || !strcmp(pg + 1, "askdelete") || !strncmp(pg + 1, "askimport", 9) ||
                   !strncmp(pg + 1, "import", 6)))
            page = SETTINGS, menu_tabs_focus(true);
        if (pg && !strncmp(pg + 1, "bubble", 6)) pick_title(atoi(pg + 7));  // (main page, with that game picked)
        if (pg && !strcmp(pg + 1, "setup")) page = SETUP;
        if (const char *p = getenv("LARECOMP_LAUNCHER_PICK")) g_src = p;  // (as if chosen)
        if (pg && !strncmp(pg + 1, "fail", 4)) page = SETUP, set_failure(atoi(pg + 5));  // (the failure messages)
        if (pg && !strncmp(pg + 1, "settings", 8) && pg[9] == ':') g_tab_request_ext = atoi(pg + 10);  // settings:<tab>
        if (pg && !strcmp(pg + 1, "delete")) page = SETUP, g_confirm_delete = true;
        if (pg && !strcmp(pg + 1, "tip")) g_settings.menu_tip_seen = false, g_tip_test = true;
        if (pg && !strcmp(pg + 1, "update")) g_update_test = true;  // (the UPDATE dialog, once the check has found one)
    }
    static int runs;  // (test: =once - only the first time, so a "Quit to Start Screen" reboot lands here)
    const char *ap = getenv("LARECOMP_LAUNCHER_AUTOPLAY");
    // (test: PLAY at once - in the first frame, so it waits for a shader pre-load as PLAY does; --preload-shaders,
    // runtime/main.c: so too, the first time only - a "Quit to Start Screen" lands on the start screen as it is)
    extern bool g_cli_preload_shaders;
    bool autoplay = (ap || (g_cli_preload_shaders && !runs)) && status().empty() && !(runs && ap && !strcmp(ap, "once"));
    g_fade_instant = autoplay || shot_at;  // (straight into the game: no fading)
    runs++;
    // an update (game files there, the game code not built for this version) or an earlier copy found: set up by itself
    // (each game that needs it, one after another: the picked one first, the others as each is done - next_update)
    auto needs_update = [&](int i) { return title_in_package(i) && g_has_files[i] && !g_state[i].empty() && !g_tried[i]; };
    bool auto_setup = !cut_short && !shot_at && (needs_update(title_index()) || !g_earlier.empty());
    if (auto_setup) g_tried[title_index()] = true;
    if (const char *t = getenv("LARECOMP_LAUNCHER_EXTRACT")) {  // (test) <folder>, or auto: what the start screen
        g_src = strcmp(t, "auto") ? t : "";                     // starts by itself; set the game files up, log, exit
        g_busy = true;
        extract_thread(NULL);
        fprintf(stderr, "[launcher] setup: %s -> %s\n", g_job.c_str(), check_game_files(g_root).empty() ? "READY" : "NOT READY");
        exit(0);
    }
    const char *setup_env = getenv("LARECOMP_LAUNCHER_SETUP");  // (test) <folder>: Set up started on the start screen
    if (setup_env || auto_setup) {
        g_src = setup_env ? setup_env : "";
        g_busy = true;
        page = SETUP;
        pthread_t th;
        pthread_create(&th, NULL, extract_thread, NULL);
        pthread_detach(th);
    }
    if (getenv("LARECOMP_LAUNCHER_DELETE")) {  // (test) what DELETE GAME FILES does, logged; then the start screen
        double gb = rt_game_files_size(g_root.c_str()) / 1e9;
        bool ok = rt_remove_game_files(g_root.c_str());
        check_title();
        fprintf(stderr, "[launcher] delete %.1f GB: %s -> %s\n", gb, ok ? "ok" : "refused", status().c_str());
    }
    ls_watch_start();
    while (!play) {
        ls_step("updating the window and the game files' state");
        menu_apply_window_requests(win);  // (the Video tab's Fullscreen)
        if (g_files_deleted) {  // (Settings > Prelaunch deleted them)
            g_files_deleted = false;
            check_title();
            if (!status().empty()) { bind_capture_cancel(); settings_save(); page = MAIN; }
        }
        SDL_Event e;
        input_gamecube_update();  // (the GameCube layout for a GameCube controller here too: its Controls page)
        ls_step("in the window's events (moving or resizing the window holds them up)");
        while (SDL_PollEvent(&e)) {
            vk_log_window_event(&e, true);
            if (page == SETTINGS && bind_capture_event(&e)) continue;  // (waiting for a new binding: controls_ui.mm)
            // the keyboard's menu keys as bound (Space accepts, Left Alt goes back: menu.mm), not while typing
            if (!io.WantTextInput && menu_key_event(&e, [](ImGuiKey k, bool down, void *) { ImGui::GetIO().AddKeyEvent(k, down); }, NULL))
                continue;
            if (!launcher_pad_event(e)) ImGui_ImplSDL3_ProcessEvent(&e);
            if (e.type == SDL_EVENT_QUIT) exit(0);
            // a folder or .nup package dropped on the window while the game files aren't set up: chosen as if picked
            // (issue #4), the Game Files window opened to set them up
            if (e.type == SDL_EVENT_DROP_FILE && e.drop.data) {
                if (status().empty()) fprintf(stderr, "[launcher] dropped on the window (the game files are set up): %s\n", e.drop.data);
                else if (use_typed_source(e.drop.data, "dropped on the window") && page != SETUP) {
                    bind_capture_cancel();
                    settings_save();
                    page = SETUP;
                }
            }
        }
        // extraction finished: re-check, load the background
        ls_step("updating the window and the game files' state");
        pthread_mutex_lock(&g_lock);
        bool busy = g_busy;
        pthread_mutex_unlock(&g_lock);
        static bool was_busy;
        if (was_busy && !busy) {
            check_title();
            if (g_has_files[title_index()]) spaceship::load_ground(title_index());
            if (status().empty()) page = MAIN;
            for (int i = 0; i < TITLE_COUNT && status().empty() && !cut_short; i++)  // (after an update: the next game's)
                if (needs_update(i)) {
                    pick_title(i), g_tried[i] = true, g_src.clear();
                    g_busy = busy = true, page = SETUP;
                    pthread_t th;
                    pthread_create(&th, NULL, extract_thread, NULL), pthread_detach(th);
                    break;
                }
        }
        was_busy = busy;
        spaceship::upload();

        {
            // one frame per refresh of the window's display: the swapchain presents without waiting (mailbox, for the
            // game's own pacing: device.c), so the start screen alone would draw as fast as the GPU goes
            static uint64_t next_frame;
            const SDL_DisplayMode *dm = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(win));
            uint64_t period = (uint64_t)(1e9 / (dm && dm->refresh_rate > 1 ? dm->refresh_rate : 60.0f)), now = plat_now_ns();
            bool on_time = next_frame > now && next_frame - now <= period;  // (else late, or the rate changed: start over)
            ls_step("waiting for the next frame");
            if (on_time) plat_sleep_until_ns(next_frame);
            next_frame = (on_time ? next_frame : now) + period;
            static const float clear_col[4] = {0.0f, 0.02f, 0.04f, 1};
            ls_step("waiting for a window image to draw in");
            if (!vk_frame_begin(clear_col)) { SDL_Delay(16); continue; }  // (minimized: nothing drawn)
            ls_step("drawing");
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplSDL3_NewFrame();
            // the backend (manual mode, no gamepads of its own) clears HasGamepad every frame, and ImGui then drops the
            // controller presses launcher_pad_event fed in and turns gamepad navigation off: set it again while a
            // controller is connected
            if (SDL_HasGamepad()) io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
            {   // (test) LARECOMP_LAUNCHER_KEYS=<frame>:<key>[,...]: a controller press at that start-screen frame,
                // let go the frame after (key: up, down, left, right, a, b, l1, r1); or a keyboard key as SDL events
                // (space, lalt, enter, esc: through the event loop, as typed)
                static struct { long at; ImGuiKey k; int sc; } tk[32];
                static int ntk = -1;
                static long tframe;
                static ImGuiKey held = ImGuiKey_None;
                static int held_sc;
                auto key_ev = [win](int sc, bool down) {  // (the window's: ImGui's backend drops other windows' keys)
                    SDL_Event ev = {};
                    ev.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
                    ev.key.scancode = (SDL_Scancode)sc, ev.key.down = down, ev.key.windowID = SDL_GetWindowID(win);
                    ev.key.key = SDL_GetKeyFromScancode((SDL_Scancode)sc, SDL_KMOD_NONE, false);
                    SDL_PushEvent(&ev);
                };
                if (ntk < 0) {
                    ntk = 0;
                    for (const char *e = getenv("LARECOMP_LAUNCHER_KEYS"); e && *e && ntk < 32;) {
                        char name[16] = "";
                        long at = 0;
                        if (sscanf(e, "%ld:%15[a-z0-9]", &at, name) == 2) {
                            static const struct { const char *n; ImGuiKey k; } map[] = {
                                {"up", ImGuiKey_GamepadDpadUp}, {"down", ImGuiKey_GamepadDpadDown},
                                {"left", ImGuiKey_GamepadDpadLeft}, {"right", ImGuiKey_GamepadDpadRight},
                                {"a", ImGuiKey_GamepadFaceDown}, {"b", ImGuiKey_GamepadFaceRight},
                                {"l1", ImGuiKey_GamepadL1}, {"r1", ImGuiKey_GamepadR1}};
                            static const struct { const char *n; int sc; } kmap[] = {
                                {"space", SDL_SCANCODE_SPACE}, {"lalt", SDL_SCANCODE_LALT}, {"enter", SDL_SCANCODE_RETURN},
                                {"esc", SDL_SCANCODE_ESCAPE}};
                            for (auto &m : map) if (!strcmp(name, m.n)) tk[ntk].at = at, tk[ntk].sc = 0, tk[ntk++].k = m.k;
                            for (auto &m : kmap) if (!strcmp(name, m.n)) tk[ntk].at = at, tk[ntk].k = ImGuiKey_None, tk[ntk++].sc = m.sc;
                        }
                        e = strchr(e, ',');
                        e = e ? e + 1 : NULL;
                    }
                }
                tframe++;
                if (held != ImGuiKey_None) io.AddKeyEvent(held, false), held = ImGuiKey_None;
                if (held_sc) key_ev(held_sc, false), held_sc = 0;
                for (int i = 0; i < ntk; i++)
                    if (tk[i].at == tframe) {
                        if (tk[i].sc) key_ev(tk[i].sc, true), held_sc = tk[i].sc;
                        else io.AddKeyEvent(tk[i].k, true), held = tk[i].k;
                    }
                if (ntk > 0) io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
                // (test) LARECOMP_LAUNCHER_DROP=<frame>:<path>: that path dropped on the window at that frame
                static const char *drop = getenv("LARECOMP_LAUNCHER_DROP");
                if (drop && atol(drop) == tframe && strchr(drop, ':')) {
                    static std::string dropped = strchr(drop, ':') + 1;
                    SDL_Event ev = {};
                    ev.type = SDL_EVENT_DROP_FILE, ev.drop.windowID = SDL_GetWindowID(win), ev.drop.data = dropped.c_str();
                    SDL_PushEvent(&ev);
                }
            }
            ImGui::NewFrame();

            ImVec2 ds = io.DisplaySize;
            float s = ds.y / 720.0f;  // layout scale (fonts are built for ~2x)
            ImGui::GetIO().FontGlobalScale = s * 0.5f;
            ImDrawList *bg = ImGui::GetBackgroundDrawList();
            spaceship::backdrop(bg, ds, title_index());
            float open = fade_open();
            if (open < 1) ImGui::GetForegroundDrawList()->AddRectFilled(ImVec2(0, 0), ds, IM_COL32(0, 0, 0, (int)(255 * (1 - open))));
            bool closing = g_close_t0 >= 0;

            ImGui::SetNextWindowPos(ImVec2(0, 0));
            ImGui::SetNextWindowSize(ds);
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0);
            ImGui::Begin("##launcher", NULL, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus);
            ImGui::PopStyleVar();
            ImGui::SetScrollX(0);  // (the start screen never scrolls: a stray nav move mustn't shift it)
            ImGui::SetScrollY(0);
            // typing in a text field / the on-screen keyboard (osk.h): B / Esc are for it, not "back" (from the frame
            // before too, so the Esc that ends the typing doesn't also leave the page)
            static bool typed_before;
            bool typing = typed_before || ui_text_busy();

            UpdateInfo upd;  // (runtime/update.c: a newer release, or one being installed)
            float upd_f = 0;
            int upd_s = update_state(&upd, &upd_f, NULL, 0);
            bool updating = upd_s == UPD_DOWNLOADING || upd_s == UPD_INSTALLING || upd_s == UPD_DONE;
            if (page == MAIN) {
                // (an update installing: the panel in front has the input; fading out into a game: nothing more to choose)
                ImGui::BeginDisabled(updating || closing);
                ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, 1.0f);
                spaceship::logo(ImGui::GetWindowDrawList(), ImVec2(ds.x * 0.5f, 142 * s), 138 * s);
                static bool focused_once;
                bool to_game = !focused_once || g_sync_closed || g_refocus == SETUP;
                focused_once = true, g_sync_closed = false;
                int ngames = 0;  // (this program's: runtime/package.h)
                for (int i = 0; i < TITLE_COUNT; i++) ngames += title_in_package(i);
                float gap = fminf(330 * s, ds.x / (ngames + 0.4f)), r = (PKG_ONE_GAME ? 112 : 98) * s;
                int was = title_index(), chosen = -1;
                for (int i = 0, k = 0; i < TITLE_COUNT; i++) {
                    if (!title_in_package(i)) continue;
                    bool hot = false, mine = busy && i == was;
                    ImVec2 c(ds.x * 0.5f + (k++ - (ngames - 1) * 0.5f) * gap, (PKG_ONE_GAME ? 380 : 372) * s);
                    if (game_item(i, c, r, s, to_game && i == was, mine, &hot)) chosen = i;
                    if (hot && i != title_index() && !busy) pick_title(i);  // (the one the cursor is on: its ground behind)
                }
                if (to_game && g_refocus == SETUP) g_refocus = MAIN;
                if (chosen >= 0 && !busy) {
                    pick_title(chosen);
                    if (status().empty()) {  // ready. The first time ever: how to reach our menu, then the game
                        if (!g_settings.menu_tip_seen) ImGui::OpenPopup("##menutip");
                        else play = true;
                    } else if (g_has_files[chosen]) {  // (its files are there: only the game code to build)
                        g_src.clear(), g_busy = true, page = SETUP;
                        pthread_t th;
                        pthread_create(&th, NULL, extract_thread, NULL), pthread_detach(th);
                    } else {
                        g_src.clear(), g_job.clear(), g_job_hint.clear(), g_job_failed = false, page = SETUP;
                        if (status() == FILES_INCOMPLETE) set_failure(FAIL_MISSING, g_short[chosen]);
                    }
                }
                if (g_tip_test) ImGui::OpenPopup("##menutip"), g_tip_test = false;
                if (menu_tip(s)) play = true;

                // the row along the bottom
                bool upd_item = upd_s == UPD_AVAILABLE || (upd_s == UPD_FAILED && upd.tag[0]);  // (a newer release: issue #36)
                std::string upd_l = std::string("Update to ") + (upd.tag[0] == 'v' ? upd.tag + 1 : upd.tag);
                enum { P_UPDATE, P_SETTINGS, P_DISCORD, P_COFFEE, P_QUIT, P_N };
                const char *label[P_N] = {upd_item ? upd_l.c_str() : NULL, "Settings", *DISCORD_INVITE ? "Discord" : NULL,
                                          "Buy Me a Coffee", "Quit"};
                float ps = 22 * s, pg = 18 * s, total = -pg;
                for (const char *l : label) if (l) total += pill_w(l, ps) + pg;
                float x = (ds.x - total) * 0.5f;
                for (int i = 0; i < P_N; i++) {
                    if (!label[i]) continue;
                    float w = pill_w(label[i], ps);
                    bool hit = pill_item(label[i], ImVec2(x, 624 * s), w, ps, s, i == P_SETTINGS && g_refocus == SETTINGS);
                    if (i == P_SETTINGS && g_refocus == SETTINGS) g_refocus = MAIN;  // (back from Settings: it stays selected)
                    x += w + pg;
                    if (i == P_UPDATE && (hit || g_update_test)) ImGui::OpenPopup("##update"), g_update_test = false;
                    if (!hit) continue;
                    if (i == P_SETTINGS) {
                        static bool opened;
                        menu_tabs_focus(!opened);  // (first time this session: Prelaunch; later: the selected tab)
                        opened = true;
                        page = SETTINGS;
                    } else if (i == P_DISCORD) {  // (the project's server, as the README links it: chat and news)
                        fprintf(stderr, "[launcher] opening the Discord invite\n");
                        SDL_OpenURL(DISCORD_INVITE);
                    } else if (i == P_COFFEE) {  // (supporting the project, as the README's badge links it)
                        fprintf(stderr, "[launcher] opening Buy Me a Coffee\n");
                        SDL_OpenURL(SUPPORT_URL);
                    } else if (i == P_QUIT) exit(0);
                }
                {   // (an install that failed: the dialog again, saying so)
                    static int was_upd = UPD_IDLE;
                    if (upd_s == UPD_FAILED && (was_upd == UPD_DOWNLOADING || was_upd == UPD_INSTALLING)) ImGui::OpenPopup("##update");
                    was_upd = upd_s;
                }
                update_popup(s);
                sync_popup(s);  // (save sync: both saves changed - which to keep)
                ImGui::PopStyleVar();
                ImGui::EndDisabled();
            } else if (page == SETTINGS) {
                // the in-game menu's tabs (runtime/ui/menu.mm), in a window like the in-game one; tabs that need a
                // loaded game say so
                float sc = ds.y / 1080.0f, w = fminf(ds.x * 0.9f, 1500 * sc), h = ds.y - 2 * 18 * sc;  // (all the height: a slim margin)
                ImGui::GetWindowDrawList()->AddRectFilled(ImGui::GetWindowPos(), ImVec2(ImGui::GetWindowPos().x + ds.x,
                                                          ImGui::GetWindowPos().y + ds.y), IM_COL32(0, 0, 0, 110));
                ImVec2 wp = ImGui::GetWindowPos();
                ImGui::SetCursorScreenPos(ImVec2(wp.x + (ds.x - w) * 0.5f, wp.y + (ds.y - h) * 0.5f));
                ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));  // (menu_window_header draws the panel)
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28 * sc, 24 * sc));
                ImGui::BeginChild("##settings", ImVec2(w, h), ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NavFlattened);
                ImGui::PopStyleVar();
                ImGui::PopStyleColor();
                ImGui::PushFont(g_font_small);
                // the in-game menu's look: the frame, the title and a close X in the corner (B / Esc too)
                bool back = menu_window_header(sc, g_font_menu, "SETTINGS");
                bool popup = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);  // (before the pages run, like the menu)
                menu_tabs_draw(sc, g_font_small, g_font_menu, false, prelaunch_tab);
                int cap_dev;
                bind_capture_active(&cap_dev, NULL, NULL);
                if (!popup && !typing && cap_dev < 0 && ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
                    (ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)))
                    back = true;
                ImGui::PopFont();
                ImGui::EndChild();
                if (back) {
                    bind_capture_cancel();
                    settings_save();
                    page = MAIN, g_refocus = SETTINGS;
                }
            } else {
                // SETUP: the game files, in a window like Settings (option rows: runtime/ui/option_rows.h) - choose the
                // folder with the game files, set up; once set up, delete. Each row's explanation on the right.
                float sc = ds.y / 1080.0f, w = fminf(ds.x * 0.9f, 1500 * sc), h = ds.y - 2 * 18 * sc;
                ImGui::GetWindowDrawList()->AddRectFilled(ImGui::GetWindowPos(), ImVec2(ImGui::GetWindowPos().x + ds.x,
                                                          ImGui::GetWindowPos().y + ds.y), IM_COL32(0, 0, 0, 110));
                ImVec2 wp = ImGui::GetWindowPos();
                ImGui::SetCursorScreenPos(ImVec2(wp.x + (ds.x - w) * 0.5f, wp.y + (ds.y - h) * 0.5f));
                ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));  // (menu_window_header draws the panel)
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28 * sc, 24 * sc));
                ImGui::BeginChild("##setup", ImVec2(w, h), ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NavFlattened);
                ImGui::PopStyleVar();
                ImGui::PopStyleColor();
                ImGui::PushFont(g_font_small);
                // Settings' card, title and close X (B / Esc too; not while setting up: the progress panel is in front)
                std::string head = std::string(title_now()->port) + " - Game files";
                bool back = menu_window_header(sc, g_font_menu, head.c_str()) && !busy;
                ImGui::Spacing();

                pthread_mutex_lock(&g_lock);
                std::string src = g_src, job = g_job, job_hint = g_job_hint;
                bool failed = g_job_failed;
                pthread_mutex_unlock(&g_lock);
                bool ready = status().empty() && !busy;  // (set up: the window offers to delete them)
                static double files_gb = -1;
                // chosen: "Selected" with a green check (long paths ran over the label); the path is in the
                // explanation, and choosing again opens the picker again
                std::string src_v = src.empty() ? "Choose..." : "Selected";
                auto check_left_of_value = [&](const std::string &v) {
                    if (v != "Selected") return;
                    ImVec2 rb = ImGui::GetItemRectMax(), ra = ImGui::GetItemRectMin();
                    float fs = ImGui::GetFontSize(), vw = ImGui::CalcTextSize(v.c_str()).x;
                    float x = rb.x - 16 * sc - vw - fs * 0.95f, cy = (ra.y + rb.y) * 0.5f, u = fs * 0.62f;
                    ImU32 g = IM_COL32(120, 220, 120, 255);
                    ImDrawList *dl = ImGui::GetWindowDrawList();
                    dl->AddLine(ImVec2(x, cy), ImVec2(x + u * 0.35f, cy + u * 0.35f), g, fs * 0.11f);
                    dl->AddLine(ImVec2(x + u * 0.35f, cy + u * 0.35f), ImVec2(x + u, cy - u * 0.4f), g, fs * 0.11f);
                };
                bool src_pkg = !src.empty() && !is_dir(src);  // (a package chosen, not a folder)
                const std::string game = std::string(title_now()->name) + " for Nintendo Switch, version " + title_now()->version;
                std::string src_d = "The folder with your own game folders (exefs/romfs) of " + game + ". The game isn't "
                                    "included with Spaceship.";
                std::string pkg_d = "Or your own game package (.nup) of " + game + ": the game files are unpacked from it.";
                if (!src.empty()) (src_pkg ? pkg_d : src_d) += "\n\nChosen: " + src;
                // the step that's running / its result, under the rows and in the Set up row's explanation
                const std::string &job_line = job;
                std::string ex_d = "Copies the game files Spaceship needs and recompiles the game from them. This only "
                                   "needs to be done once and may take a while. Your own files aren't changed.";
                if (src.empty() && !g_earlier.empty())
                    ex_d = "Uses the game files of your earlier copy of Spaceship, in " + g_earlier + " (that copy stays "
                           "as it is), and brings over its saves and settings.";
                else if (src.empty() && status() == FILES_INCOMPLETE)
                    ex_d = "Choose your game files folder above first: some of the game's files are missing from "
                           "Spaceship's copy.";
                else if (src.empty() && check_copied_files(g_root).empty())
                    ex_d = "Recompiles the game for this version of Spaceship. Your game files and saves stay as they are.";
                if (!job.empty()) ex_d += "\n\n" + job + (job_hint.empty() ? "" : ".\n" + job_hint);

                // the controller's cursor starts on the first row (not the X), a few frames while the window lays out
                static int seen_frame = -10, focus_first;  // (not drawn last frame: the window has just opened)
                if (seen_frame != ImGui::GetFrameCount() - 1) focus_first = 4;
                seen_frame = ImGui::GetFrameCount();
                auto first_row = [&] {
                    if (focus_first > 0 && focus_first--) ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
                };
                opt_begin("##files", sc);
                static std::string src_before;  // (a new choice: the explanation shows it, "Chosen: ...")
                if (src != src_before) src_before = src, opt_desc_refresh();
                if (!ready) {
                    opt_section("Your copy of the game");
                    if (busy) opt_disable_next();
                    std::string folder_v = src_pkg ? "Choose..." : src_v, pkg_v = src_pkg ? src_v : "Choose...";
                    if (opt_action("Game files folder", folder_v.c_str(), src_d.c_str(), true)) {
                        fprintf(stderr, "[launcher] the folder picker asked for\n");
                        SDL_ShowOpenFolderDialog(picked, NULL, win, NULL, false);
                    }
                    check_left_of_value(folder_v);
                    first_row();
                    if (busy) opt_disable_next();
                    static const SDL_DialogFileFilter nup_filter[] = {{"Switch game package (.nup)", "nup"}};
                    if (opt_action("Game package (.nup)", pkg_v.c_str(), pkg_d.c_str(), true)) {
                        fprintf(stderr, "[launcher] the .nup file picker asked for\n");
                        SDL_ShowOpenFileDialog(picked, NULL, win, nup_filter, 1, NULL, false);
                    }
                    check_left_of_value(pkg_v);
                    // the path typed in instead (issue #4: a desktop where no picker opens; a Steam Deck in Game Mode,
                    // with the on-screen keyboard), cleared once it's taken
                    static char typed[1024];
                    std::string typed_d = "Or type the path of the game files folder (the one with exefs and romfs) or of "
                                          "the .nup package, then Enter. Dragging the folder or package onto this window "
                                          "works too.";
                    if (!src.empty()) typed_d += "\n\nChosen: " + src;
                    if (busy) opt_disable_next();
                    if (opt_text("Or type its path", typed, sizeof typed, "Type...", typed_d.c_str()) &&
                        use_typed_source(typed, "typed in"))
                        typed[0] = 0;
                    opt_section("Set up");
                    if (busy) opt_disable_next();
                    if (opt_toggle("Use all processor cores", &g_settings.setup_all_cores, true,
                                   "Recompiles on every core of your processor, so setup finishes sooner.\n\nTurn it off "
                                   "if setup fails, or your PC freezes or restarts during it: half the cores, slower but "
                                   "easier on the processor."))
                        settings_save();
                    if (busy || (src.empty() && g_earlier.empty() &&
                                 (!check_copied_files(g_root).empty() || status() == FILES_INCOMPLETE)))
                        opt_disable_next();
                    if (opt_action("Set up game files", busy ? "Working..." : "", ex_d.c_str(), true)) {
                        pthread_mutex_lock(&g_lock);
                        g_busy = true;
                        pthread_mutex_unlock(&g_lock);
                        pthread_t t;
                        pthread_create(&t, NULL, extract_thread, NULL);
                        pthread_detach(t);
                    }
                    files_gb = -1;  // (re-measured after a setup)
                } else {
                    // DELETE: frees Spaceship's copy (runtime/paths.c removes only what the setup made, only inside
                    // the data root). Saves, settings and the user's own files stay.
                    if (files_gb < 0) files_gb = rt_game_files_size(g_root.c_str()) / 1e9;
                    char gb[32];
                    snprintf(gb, sizeof gb, "%.1f GB", files_gb);
                    opt_section("Game files");
                    if (!g_confirm_delete) {
                        if (opt_action("Delete game files", gb, "Frees the space Spaceship's copy of the game files takes. "
                                       "Saves and settings are kept, and your own game files aren't touched: you can "
                                       "set the game files up again from them.", true))
                            g_confirm_delete = true;
                        first_row();
                    } else {
                        if (opt_action("Yes, delete them", gb, "Deletes the extracted game files now.", true)) {
                            bool ok = rt_remove_game_files(g_root.c_str());
                            check_title();
                            if (ok) set_job("Game files deleted.");
                            else set_job("Couldn't delete the game files", true, "They aren't in Spaceship's data folder, "
                                         "so they were left alone.");
                            g_confirm_delete = false, files_gb = -1;
                        }
                        if (opt_action("Cancel", "", "Keeps the game files.", true)) g_confirm_delete = false;
                    }
                }
                if (!job_line.empty()) {  // the current step / result
                    ImGui::Dummy(ImVec2(0, 14 * sc));
                    ImGui::PushTextWrapPos(0);
                    ImGui::TextColored(failed ? theme::bad : busy ? theme::accent : theme::good, "%s", job_line.c_str());
                    if (failed && !job_hint.empty())  // (what to do next, in the rows' own text colour)
                        ImGui::TextColored(ImVec4(0.86f, 0.85f, 0.80f, 1), "%s", job_hint.c_str());
                    ImGui::PopTextWrapPos();
                }
                opt_end();
                if (g_confirm_delete && (ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) ||
                                         ImGui::IsKeyPressed(ImGuiKey_Escape, false)))
                    g_confirm_delete = false;  // (B / Esc: back out of the question first)
                else if (!busy && !typing && (ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false) ||
                                              ImGui::IsKeyPressed(ImGuiKey_Escape, false)))
                    back = true;
                ImGui::PopFont();
                ImGui::EndChild();
                if (back && !busy) {
                    settings_save();
                    g_confirm_delete = false;
                    page = MAIN, g_refocus = SETUP;
                }
                static bool test_busy = getenv("LARECOMP_LAUNCHER_SHOT") && strstr(getenv("LARECOMP_LAUNCHER_SHOT"), ":extracting");
                if (busy || test_busy) {  // extracting: everything dimmed, a progress bar in front (input waits)
                    float f = test_busy ? 0.42f : extract_progress();
                    // (while the game code is built: what's happening, on whose files - runtime/gamebuild.c)
                    bool recompiling = g_build_frac >= 0;
                    int kind = test_busy ? SETUP_NEW : (int)g_setup_kind;
                    const char *title = recompiling ? (kind == SETUP_NEW ? "Recompiling the game" : "Updating the game")
                                        : kind == SETUP_EARLIER ? "Bringing over your game files" : "Setting up the game files";
                    const char *notes[] = {
                        !recompiling ? "From your earlier copy of Spaceship, which stays as it is."
                        : kind == SETUP_NEW ? "This only needs to be done once and may take a while."
                                            : "Once for this version; it may take a while. Your game files and saves stay."};
                    char line[200];
                    snprintf(line, sizeof line, "%s   %d%%", test_busy ? "Setting up the game files..." : job.c_str(),
                             (int)(f * 100));
                    progress_panel(ds, sc, title, line, notes, recompiling || kind == SETUP_EARLIER ? 1 : 0, f);
                }
            }

            // the version (lower right), and save sync when it's on (lower left) - not under the Settings / Game Files windows
            if (page == MAIN) {
                ImDrawList *dl = ImGui::GetWindowDrawList();
                auto line = [&](ImVec2 p, float size, ImU32 col, const char *t) {
                    dl->AddText(g_font_small, size, ImVec2(p.x + 1.5f * s, p.y + 1.5f * s), IM_COL32(0, 6, 10, 190), t);
                    dl->AddText(g_font_small, size, p, col, t);
                };
                std::string ver = std::string("Spaceship ") + (&LARECOMP_VERSION[1]);
                float vs = 17 * s;
                ImVec2 vz = g_font_small->CalcTextSizeA(vs, FLT_MAX, 0, ver.c_str());
                line(ImVec2(ds.x - 26 * s - vz.x, ds.y - 20 * s - vz.y), vs, theme::u32(theme::text_dim, 0.85f), ver.c_str());
                RecompSavesStatus st;
                recomp_saves_status(&st);  // (runtime/save_sync.c)
                if (st.phase != RECOMP_SAVES_OFF) {
                    bool warn = st.phase == RECOMP_SAVES_CONFLICT || st.phase == RECOMP_SAVES_FAILED;
                    std::string t = std::string("Save sync: ") + sync_word(st);
                    line(ImVec2(26 * s, ds.y - 20 * s - vz.y), vs, theme::u32(warn ? theme::warn : theme::text_dim, 0.85f), t.c_str());
                }
            }
            ImGui::End();
            ImGui::PopStyleColor();
            osk_draw(g_font_menu, s * 0.7f);  // (a text field activated with the controller)
            typed_before = ui_text_busy();

            // (no shaders to wait for: these games build every pipeline they list themselves as they start, runtime/hle/gvk.c)
            if (autoplay) play = true, autoplay = false;

            {   // an update being installed (runtime/update.c): its progress in front
                if (updating) {
                    char line[160], title[80];
                    snprintf(title, sizeof title, "Updating to %s", upd.tag[0] == 'v' ? upd.tag + 1 : upd.tag);
                    if (upd_s == UPD_DOWNLOADING && upd.size)
                        snprintf(line, sizeof line, "Downloading: %.0f of %.0f MB", upd_f * upd.size / 1e6, upd.size / 1e6);
                    else snprintf(line, sizeof line, upd_s == UPD_DOWNLOADING ? "Downloading..." :
                                                     upd_s == UPD_INSTALLING ? "Installing..." : "Restarting...");
                    const char *notes[] = {"Your game files, saves and settings stay."};
                    progress_panel(ds, ds.y / 1080.0f, title, line, notes, 1, upd_s == UPD_DOWNLOADING ? upd_f : 1);
                }
            }

            ImGui::Render();
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), (VkCommandBuffer)vk_frame_cmd());
            bool shot = shot_at && ++frame == shot_at;
            ls_step("presenting the frame");
            vk_frame_end(shot ? getenv("LARECOMP_SHOT_PATH") ? getenv("LARECOMP_SHOT_PATH") : "build/launcher.png" : NULL);
            ls_step("drawing");
            if (shot) exit(0);
            // a game chosen: the fade out first, then the game (the frames until then keep drawing it)
            static const char *close_test = getenv("LARECOMP_LAUNCHER_CLOSE");  // (test: PLAY at that frame, with
            if (close_test && frame == atol(close_test)) play = true;              //  LARECOMP_LAUNCHER_SHOT's count)
            double now_s = SDL_GetTicksNS() / 1e9;
            if (play && !g_fade_instant && g_close_t0 < 0) g_close_t0 = now_s, play = false;
            else if (g_close_t0 >= 0 && now_s - g_close_t0 >= FADE_OUT_S + 0.05) play = true;
            static int restart_in = 3;  // (installed: "Restarting..." on screen, then the new version)
            if (upd_s == UPD_DONE && --restart_in <= 0) {
                settings_save();
                update_restart();
            }
        }
    }
    // play: hand the window to the game
    g_ls_step.store(nullptr);
    g_settings.last_title = title_index();
    settings_save();
    spaceship::finish();
    vk_imgui_backend_shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext(ctx);
    ImGui::SetCurrentContext(prev_ctx);
    g_start_screen = 0;
}
