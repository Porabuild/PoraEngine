// The window of new games on Windows: its picture, keys, mouse and gamepad. Part of `pora_dx12_game.c`.
#ifndef PORA_DX12_WINDOW_H
#define PORA_DX12_WINDOW_H

#define BACKS 3u

// `WindowInput` in packages/pora_metal/metal.blood. New games read none of the numbers that stay 0 here.
typedef struct {
    float move_x, move_z;
    uint32_t dash, diag_mode, reload_requested, quit_requested, width, height;
    float cursor_ndc_x, cursor_ndc_y;
    uint32_t buttons, rpg_cmd_op, rpg_cmd_arg, key_codes[4];
    float mouse_dx, mouse_dy;
    uint32_t pad_buttons;
    float pad_sticks[4];
} WindowInput;
_Static_assert(sizeof(WindowInput) == 96, "WindowInput size must match Blood");

typedef struct {
    HWND hwnd; // none for a game that draws without showing it
    IDXGISwapChain3 *chain;
    HANDLE turn; // the screen can take another picture
    Res back[BACKS];
    uint32_t w, h;
    bool keys[128], tapped[128]; // by macOS key code; tapped: pressed since the last poll, even if already released
    uint32_t down, clicked;      // mouse buttons: left, right
    float dx, dy;
    LONG at_x, at_y;             // of a pointer that reports places instead of steps, as over Remote Desktop
    bool at_known, quit, wants_pointer, has_pointer;
    bool traced; // showed a ray traced picture before
} Window;

// Keys count by their place on the keyboard, as on the Mac. Index: scan code; value: macOS key code + 1.
static const uint8_t KEY_OF_SCAN[128] = {
    [0x01] = 54, [0x02] = 19, [0x03] = 20, [0x04] = 21, [0x05] = 22, [0x06] = 24, [0x07] = 23, [0x08] = 27, [0x09] = 29, [0x0A] = 26, [0x0B] = 30, // Escape, 1 to 9, 0
    [0x0F] = 49, [0x10] = 13, [0x11] = 14, [0x12] = 15, [0x13] = 16, [0x14] = 18, [0x15] = 17, [0x16] = 33, [0x17] = 35, [0x18] = 32, [0x19] = 36, [0x1C] = 37, // Tab, Q to P, Enter
    [0x1E] = 1, [0x1F] = 2, [0x20] = 3, [0x21] = 4, [0x22] = 6, [0x23] = 5, [0x24] = 39, [0x25] = 41, [0x26] = 38, // A to L
    [0x2C] = 7, [0x2D] = 8, [0x2E] = 9, [0x2F] = 10, [0x30] = 12, [0x31] = 46, [0x32] = 47, [0x39] = 50, // Z to M, Space
};
enum { KEY_ESCAPE = 53, KEY_SHIFT = 56, KEY_CONTROL = 59, KEY_LEFT = 123, KEY_RIGHT = 124, KEY_DOWN = 125, KEY_UP = 126, KEY_NONE = 128 };

static uint32_t key_of(WPARAM vk, LPARAM info) {
    switch (vk) {
        case VK_SHIFT: return KEY_SHIFT;
        case VK_CONTROL: return KEY_CONTROL;
        case VK_UP: return KEY_UP;
        case VK_DOWN: return KEY_DOWN;
        case VK_LEFT: return KEY_LEFT;
        case VK_RIGHT: return KEY_RIGHT;
        default: break;
    }
    uint32_t scan = ((uint32_t)info >> 16u) & 0x1FFu;                    // 0x100: an extended key
    if (scan == 0u) {                                                    // sent by a program
        scan = MapVirtualKeyW((UINT)vk, MAPVK_VK_TO_VSC_EX);
        if (scan > 0xFFu) scan = (scan & 0xFFu) | 0x100u;
    }
    if (scan == 0x11Cu) scan = 0x1Cu; // Enter of the number pad. The other extended keys, such as volume, share numbers with letters.
    uint32_t key = scan < 128u ? KEY_OF_SCAN[scan] : 0u;
    return key ? key - 1u : KEY_NONE;
}

// Hides the pointer and keeps it in the window while the game wants to look around with the mouse
static void hold_pointer(Window *w) {
    bool hold = w->wants_pointer && w->hwnd && GetForegroundWindow() == w->hwnd && !IsIconic(w->hwnd);
    if (hold) {
        RECT r;
        GetClientRect(w->hwnd, &r);
        MapWindowPoints(w->hwnd, NULL, (POINT *)&r, 2u);
        ClipCursor(&r);
    }
    if (hold == w->has_pointer) return;
    w->has_pointer = hold;
    ShowCursor(!hold);
    if (!hold) ClipCursor(NULL);
}

static void moved(Window *w, const RAWMOUSE *m) {
    if ((m->usFlags & MOUSE_MOVE_ABSOLUTE) == 0u) {
        w->dx += (float)m->lLastX;
        w->dy += (float)m->lLastY;
        return;
    }
    bool all = (m->usFlags & MOUSE_VIRTUAL_DESKTOP) != 0u;
    if (w->at_known) {
        w->dx += (float)(m->lLastX - w->at_x) * (float)GetSystemMetrics(all ? SM_CXVIRTUALSCREEN : SM_CXSCREEN) / 65535.0f;
        w->dy += (float)(m->lLastY - w->at_y) * (float)GetSystemMetrics(all ? SM_CYVIRTUALSCREEN : SM_CYSCREEN) / 65535.0f;
    }
    w->at_x = m->lLastX;
    w->at_y = m->lLastY;
    w->at_known = true;
}

static LRESULT CALLBACK on_message(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    Window *w = (Window *)GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    if (!w) return DefWindowProcW(hwnd, msg, wp, lp);
    switch (msg) {
        case WM_CLOSE: w->quit = true; return 0;
        case WM_ERASEBKGND: return 1;
        case WM_SYSCOMMAND: if ((wp & 0xFFF0u) == SC_KEYMENU) return 0; break; // Alt alone would stop the game for a menu that is not there
        case WM_KEYDOWN: case WM_SYSKEYDOWN: case WM_KEYUP: case WM_SYSKEYUP: {
            bool down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
            uint32_t key = key_of(wp, lp);
            if (key < KEY_NONE) { w->keys[key] = down; w->tapped[key] |= down; }
            if (down && key == KEY_ESCAPE) w->quit = true;
            break;
        }
        case WM_LBUTTONDOWN: case WM_RBUTTONDOWN: {
            uint32_t b = msg == WM_LBUTTONDOWN ? 1u : 2u;
            w->down |= b;
            w->clicked |= b;
            SetCapture(hwnd); // to hear of the release outside of the window
            return 0;
        }
        case WM_LBUTTONUP: case WM_RBUTTONUP:
            w->down &= ~(msg == WM_LBUTTONUP ? 1u : 2u);
            if (w->down == 0u) ReleaseCapture();
            return 0;
        case WM_INPUT: {
            RAWINPUT in;
            UINT size = sizeof(in);
            if (GetRawInputData((HRAWINPUT)lp, RID_INPUT, &in, &size, sizeof(RAWINPUTHEADER)) != (UINT)-1 && in.header.dwType == RIM_TYPEMOUSE) moved(w, &in.data.mouse);
            break;
        }
        case WM_KILLFOCUS: // releases are not reported any more
            memset(w->keys, 0, sizeof(w->keys));
            w->down = 0u;
            w->at_known = false;
            break;
        case WM_DPICHANGED: {
            const RECT *r = (const RECT *)lp;
            SetWindowPos(hwnd, NULL, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
            return 0;
        }
        default: break;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static bool find_backs(Window *w) {
    for (uint32_t i = 0; i < BACKS; i++) {
        w->back[i] = (Res){ .state = D3D12_RESOURCE_STATE_PRESENT, .w = w->w, .h = w->h };
        if (!ok(IDXGISwapChain3_GetBuffer(w->chain, i, &IID_ID3D12Resource, (void **)&w->back[i].res), "pictures of a window")) return false;
    }
    return true;
}
static void leave_backs(Window *w) {
    for (uint32_t i = 0; i < BACKS; i++) if (w->back[i].res) { ID3D12Resource_Release(w->back[i].res); w->back[i].res = NULL; }
}

static bool show_window(Window *w, uint32_t width, uint32_t height, const char *title) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2); // refused when it is set already
    HINSTANCE self = GetModuleHandleW(NULL);
    WNDCLASSEXW c = { .cbSize = sizeof(c), .lpfnWndProc = on_message, .hInstance = self, .hCursor = LoadCursorW(NULL, (LPCWSTR)IDC_ARROW), .hbrBackground = (HBRUSH)(COLOR_WINDOWTEXT + 1), .lpszClassName = L"PoraGame" };
    RegisterClassExW(&c);
    wchar_t name[256] = L"Pora Engine";
    if (title && title[0]) { MultiByteToWideChar(CP_UTF8, 0, title, -1, name, 255); name[255] = 0; }
    HWND hwnd = CreateWindowExW(0, c.lpszClassName, name, WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 640, 360, NULL, NULL, self, NULL);
    if (!hwnd) { pora_gpu_error_set("Windows opened no window (%lu)", GetLastError()); return false; }
    w->hwnd = hwnd;
    // As large as asked for at the size this screen shows things, in the middle, and never larger than the screen
    UINT dpi = GetDpiForWindow(hwnd);
    RECT r = { 0, 0, MulDiv((int)width, (int)dpi, 96), MulDiv((int)height, (int)dpi, 96) };
    AdjustWindowRectExForDpi(&r, WS_OVERLAPPEDWINDOW, FALSE, 0, dpi);
    MONITORINFO m = { .cbSize = sizeof(m) };
    GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &m);
    LONG room_w = m.rcWork.right - m.rcWork.left, room_h = m.rcWork.bottom - m.rcWork.top, ww = r.right - r.left, wh = r.bottom - r.top;
    if (ww > room_w) ww = room_w;
    if (wh > room_h) wh = room_h;
    SetWindowPos(hwnd, NULL, m.rcWork.left + (room_w - ww) / 2, m.rcWork.top + (room_h - wh) / 2, ww, wh, SWP_NOZORDER | SWP_NOACTIVATE);
    GetClientRect(hwnd, &r);
    w->w = r.right > 0 ? (uint32_t)r.right : 1u;
    w->h = r.bottom > 0 ? (uint32_t)r.bottom : 1u;

    DXGI_SWAP_CHAIN_DESC1 d = { .Width = w->w, .Height = w->h, .Format = SDR, .SampleDesc = { 1u, 0u }, .BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT, .BufferCount = BACKS, .Scaling = DXGI_SCALING_STRETCH,
                                .SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD, .Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT };
    IDXGISwapChain1 *chain = NULL;
    if (!ok(IDXGIFactory6_CreateSwapChainForHwnd(g.factory, (IUnknown *)g.queue, hwnd, &d, NULL, NULL, &chain), "a window's pictures")) return false;
    HRESULT hr = IDXGISwapChain1_QueryInterface(chain, &IID_IDXGISwapChain3, (void **)&w->chain);
    IDXGISwapChain1_Release(chain);
    if (!ok(hr, "a window's pictures")) return false;
    IDXGIFactory6_MakeWindowAssociation(g.factory, hwnd, DXGI_MWA_NO_ALT_ENTER);
    IDXGISwapChain3_SetMaximumFrameLatency(w->chain, 2u);
    w->turn = IDXGISwapChain3_GetFrameLatencyWaitableObject(w->chain);
    if (!find_backs(w)) return false;

    RAWINPUTDEVICE mouse = { .usUsagePage = 1u, .usUsage = 2u, .hwndTarget = hwnd };
    if (!RegisterRawInputDevices(&mouse, 1u, sizeof(mouse))) { pora_gpu_error_set("Windows reports no mouse movement (%lu)", GetLastError()); return false; }
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR)w);
    ShowWindow(hwnd, SW_SHOW);
    SetForegroundWindow(hwnd);
    return true;
}

void pora_dx12_game_win_close(uint64_t window) {
    Window *w = (Window *)(uintptr_t)window;
    if (!w) return;
    wait_idle();
    w->wants_pointer = false;
    hold_pointer(w);
    leave_backs(w);
    if (w->turn) CloseHandle(w->turn);
    if (w->chain) IDXGISwapChain3_Release(w->chain);
    if (w->hwnd) { SetWindowLongPtrW(w->hwnd, GWLP_USERDATA, 0); DestroyWindow(w->hwnd); }
    free(w);
}

// `present` 0 draws every picture without showing it, to time the picture alone: then there is no window either
uint64_t pora_dx12_game_win_open(uint32_t width, uint32_t height, const char *title, uint32_t activate, uint32_t present) {
    (void)activate;
    if (!here()) return 0u;
    Window *w = calloc(1u, sizeof(*w));
    if (!w) return 0u;
    w->w = width > 0u ? width : 1280u;
    w->h = height > 0u ? height : 720u;
    if (present != 0u && !show_window(w, w->w, w->h, title)) { pora_dx12_game_win_close((uint64_t)(uintptr_t)w); return 0u; }
    return (uint64_t)(uintptr_t)w;
}

void pora_dx12_game_win_capture_pointer(uint64_t window, uint32_t capture) {
    Window *w = (Window *)(uintptr_t)window;
    if (!w) return;
    w->wants_pointer = capture != 0u;
    hold_pointer(w);
}

typedef DWORD(WINAPI *PadState)(DWORD, XINPUT_STATE *);

static void stick(float out[2], SHORT x, SHORT y, float dead) {
    float fx = fmaxf((float)x / 32767.0f, -1.0f), fy = fmaxf((float)y / 32767.0f, -1.0f), len = sqrtf(fx * fx + fy * fy);
    dead /= 32767.0f;
    // A stick that nobody touches is never exactly in the middle
    float k = len <= dead ? 0.0f : fminf((len - dead) / (1.0f - dead), 1.0f) / len;
    out[0] = fx * k;
    out[1] = fy * k;
}

static void read_gamepad(WindowInput *out) {
    static PadState state;
    static bool looked;
    static ULONGLONG again[XUSER_MAX_COUNT]; // asking for a gamepad that is not there takes long
    if (!looked) {
        looked = true;
        HMODULE lib = LoadLibraryExW(L"xinput1_4.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (lib) state = (PadState)(void *)GetProcAddress(lib, "XInputGetState");
    }
    for (DWORD i = 0; state && i < XUSER_MAX_COUNT; i++) {
        XINPUT_STATE s = {0};
        ULONGLONG now = GetTickCount64();
        if (now < again[i]) continue;
        if (state(i, &s) != ERROR_SUCCESS) { again[i] = now + 1000u + i * 250u; continue; }
        static const WORD bits[13] = { XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT,
                                       XINPUT_GAMEPAD_DPAD_RIGHT, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_RIGHT_SHOULDER, 0u, 0u, XINPUT_GAMEPAD_START };
        for (uint32_t k = 0; k < 13u; k++) if ((s.Gamepad.wButtons & bits[k]) != 0u) out->pad_buttons |= 1u << k;
        if (s.Gamepad.bLeftTrigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD) out->pad_buttons |= 1u << 10;
        if (s.Gamepad.bRightTrigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD) out->pad_buttons |= 1u << 11;
        stick(&out->pad_sticks[0], s.Gamepad.sThumbLX, s.Gamepad.sThumbLY, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE);
        stick(&out->pad_sticks[2], s.Gamepad.sThumbRX, s.Gamepad.sThumbRY, XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE);
        return;
    }
}

int32_t pora_dx12_game_win_poll(uint64_t window, WindowInput *out) {
    if (!out) return -1;
    *out = (WindowInput){0};
    Window *w = (Window *)(uintptr_t)window;
    if (!w) { out->quit_requested = 1u; return -1; }
    if (w->hwnd) {
        MSG m;
        while (PeekMessageW(&m, NULL, 0u, 0u, PM_REMOVE)) { TranslateMessage(&m); DispatchMessageW(&m); }
        // Of two Shift keys Windows reports only the last release
        if (GetFocus() == w->hwnd) {
            w->keys[KEY_SHIFT] = GetKeyState(VK_SHIFT) < 0;
            w->keys[KEY_CONTROL] = GetKeyState(VK_CONTROL) < 0;
        }
        hold_pointer(w);
        RECT r;
        POINT p;
        GetClientRect(w->hwnd, &r);
        if (r.right > 0 && r.bottom > 0) {
            out->width = (uint32_t)r.right;
            out->height = (uint32_t)r.bottom;
            if (GetCursorPos(&p) && ScreenToClient(w->hwnd, &p)) {
                out->cursor_ndc_x = fmaxf(-1.0f, fminf(1.0f, (float)p.x / (float)r.right * 2.0f - 1.0f));
                out->cursor_ndc_y = fmaxf(-1.0f, fminf(1.0f, 1.0f - (float)p.y / (float)r.bottom * 2.0f));
            }
        }
        if (GetForegroundWindow() == w->hwnd) read_gamepad(out); // as on a Mac
    }
    if (out->width == 0u) { out->width = w->w; out->height = w->h; }
    out->quit_requested = w->quit;
    out->buttons = w->down | w->clicked;
    out->mouse_dx = w->dx;
    out->mouse_dy = w->dy;
    w->clicked = 0u;
    w->dx = w->dy = 0.0f;
    for (uint32_t k = 0; k < 128u; k++) if (w->keys[k] || w->tapped[k]) out->key_codes[k / 32u] |= 1u << (k % 32u);
    memset(w->tapped, 0, sizeof(w->tapped));
    return 0;
}

int32_t pora_dx12_game_win_present(uint64_t window, const FrameUniforms *uniforms, const DrawInstance *instances, size_t instance_count, const PointLightGpu *lights, size_t light_count, uint64_t *stats) {
    (void)stats;
    Window *w = (Window *)(uintptr_t)window;
    if (!w || !uniforms) return -1;
    Res *into = NULL;
    if (w->hwnd) {
        RECT r;
        GetClientRect(w->hwnd, &r);
        if (r.right <= 0 || r.bottom <= 0) { Sleep(10u); return 0; } // minimised
        if ((uint32_t)r.right != w->w || (uint32_t)r.bottom != w->h) {
            if (!wait_idle()) return -8;
            leave_backs(w);
            w->w = (uint32_t)r.right;
            w->h = (uint32_t)r.bottom;
            if (!ok(IDXGISwapChain3_ResizeBuffers(w->chain, BACKS, w->w, w->h, SDR, DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT), "resizing a window") || !find_backs(w)) return -8;
        }
        WaitForSingleObject(w->turn, 1000u);
        into = &w->back[IDXGISwapChain3_GetCurrentBackBufferIndex(w->chain)];
    }
    g.rays.going_on = w->traced;
    bool drawn = draw_picture(uniforms, instances, instance_count, lights, light_count, w->w, w->h, into, into ? D3D12_RESOURCE_STATE_PRESENT : D3D12_RESOURCE_STATE_RENDER_TARGET);
    g.rays.going_on = false;
    if (!drawn || (into && !ok(IDXGISwapChain3_Present(w->chain, 1u, 0u), "showing a picture"))) return -8;
    // Traced light collects for a while before its first picture; the pictures after it must not wait for that
    if (g.t.rays.collected) {
        if (!wait_idle()) return -8;
        g.t.rays.collected = false;
        w->traced = true;
    }
    return 0;
}

#endif
