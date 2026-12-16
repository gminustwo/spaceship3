// Pikmin 1 and 2's shaders (Nintendo's Hagi, made for the Switch's NVIDIA GPU) as AMD's and Intel's GPUs need them.
//
// The GameCube's models pick a position matrix per vertex (the bending parts: leaves, grass, the onions' legs), and the
// games' vertex shaders find it in an array of uniform buffers (set 3: the matrix memory in four pieces of 16 rows)
// with an index worked out per vertex. Vulkan needs such an index marked NonUniform when the invocations working
// together can differ in it; the games' shaders don't mark it. NVIDIA's GPUs take the right buffer for each vertex
// anyway. AMD's read one descriptor for the whole group (the first vertex's): the others' matrices came from the wrong
// piece and those vertices were thrown across the picture - long spikes and flat walls of leaf on the Steam Deck.
//
// So each module is looked through as the game makes it: every access chain into an array of uniform (or storage)
// buffers whose first index isn't a constant gets the NonUniform decoration, as does every pointer and load made from
// it, with the capabilities that asks for (and SPV_EXT_descriptor_indexing in modules older than SPIR-V 1.5).
// A module without such an access is left as it is. Needs shaderUniformBufferArrayNonUniformIndexing (device.c).
// LARECOMP_GVK_NONUNIFORM=0: the modules as the game made them (test).
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    OP_EXTENSION = 10, OP_CAPABILITY = 17, OP_TYPE_ARRAY = 28, OP_TYPE_RUNTIME_ARRAY = 29, OP_TYPE_POINTER = 32,
    OP_CONSTANT_TRUE = 41, OP_SPEC_CONSTANT_OP = 52, OP_VARIABLE = 59, OP_LOAD = 61, OP_ACCESS_CHAIN = 65,
    OP_IN_BOUNDS_ACCESS_CHAIN = 66, OP_PTR_ACCESS_CHAIN = 67, OP_DECORATE = 71, OP_MEMBER_DECORATE = 72,
    OP_DECORATION_GROUP = 73, OP_GROUP_DECORATE = 74, OP_GROUP_MEMBER_DECORATE = 75, OP_COPY_OBJECT = 83,
    OP_DECORATE_ID = 332, OP_DECORATE_STRING = 5632, OP_MEMBER_DECORATE_STRING = 5633,
    SC_UNIFORM = 2, SC_STORAGE_BUFFER = 12,
    DEC_NON_UNIFORM = 5300, CAP_SHADER_NON_UNIFORM = 5301, CAP_UBO_ARRAY_NON_UNIFORM = 5306, CAP_SSBO_ARRAY_NON_UNIFORM = 5307,
};

static bool is_annotation(uint32_t op) {
    return op == OP_DECORATE || op == OP_MEMBER_DECORATE || op == OP_DECORATION_GROUP || op == OP_GROUP_DECORATE ||
           op == OP_GROUP_MEMBER_DECORATE || op == OP_DECORATE_ID || op == OP_DECORATE_STRING || op == OP_MEMBER_DECORATE_STRING;
}

// The module with the marks added (malloc'd, *out_words long), or NULL: nothing to mark, or not a module understood.
uint32_t *gvk_spirv_nonuniform(const uint32_t *code, size_t words, size_t *out_words) {
    if (words < 5 || code[0] != 0x07230203u) return NULL;
    const uint32_t bound = code[3];
    if (!bound || bound > (1u << 22)) return NULL;
    // per id: 1 constant, 2 a pointer type to an array in Uniform / StorageBuffer, 3 a variable of one (Uniform),
    // 4 of one (StorageBuffer), 8 marked NonUniform (a pointer from one by a computed index, or a load through one)
    uint8_t *id = calloc(bound, 1);
    uint32_t *ptr_class = calloc(bound, sizeof *ptr_class);  // a pointer type's storage class + 1
    uint32_t *ptr_to = calloc(bound, sizeof *ptr_to);        // its pointee
    uint8_t *is_array = calloc(bound, 1);
    if (!id || !ptr_class || !ptr_to || !is_array) { free(id), free(ptr_class), free(ptr_to), free(is_array); return NULL; }
    size_t last_cap = 0, last_annot = 0, marks = 0;
    bool has_ext = false, has_caps[3] = {false, false, false}, bad = false, ssbo = false;
    for (size_t i = 5; i < words;) {
        const uint32_t n = code[i] >> 16, op = code[i] & 0xffff;
        if (!n || i + n > words) { bad = true; break; }
        const uint32_t *w = &code[i];
        if (op == OP_CAPABILITY && n >= 2) {
            last_cap = i + n;
            if (w[1] == CAP_SHADER_NON_UNIFORM) has_caps[0] = true;
            if (w[1] == CAP_UBO_ARRAY_NON_UNIFORM) has_caps[1] = true;
            if (w[1] == CAP_SSBO_ARRAY_NON_UNIFORM) has_caps[2] = true;
        } else if (op == OP_EXTENSION && n >= 2) {
            if (!strncmp((const char *)&w[1], "SPV_EXT_descriptor_indexing", (n - 1) * 4)) has_ext = true;
        } else if (is_annotation(op)) last_annot = i + n;
        else if ((op >= OP_CONSTANT_TRUE && op <= OP_SPEC_CONSTANT_OP) && n >= 3 && w[2] < bound) id[w[2]] = 1;
        else if ((op == OP_TYPE_ARRAY || op == OP_TYPE_RUNTIME_ARRAY) && n >= 3 && w[1] < bound) is_array[w[1]] = 1;
        else if (op == OP_TYPE_POINTER && n >= 4 && w[1] < bound) ptr_class[w[1]] = w[2] + 1, ptr_to[w[1]] = w[3];
        else if (op == OP_VARIABLE && n >= 4 && w[1] < bound && w[2] < bound) {
            const uint32_t t = w[1], sc = ptr_class[t] ? ptr_class[t] - 1 : ~0u;
            if ((sc == SC_UNIFORM || sc == SC_STORAGE_BUFFER) && ptr_to[t] < bound && is_array[ptr_to[t]])
                id[w[2]] = sc == SC_UNIFORM ? 3 : 4;
        } else if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN || op == OP_PTR_ACCESS_CHAIN) && n >= 4 &&
                   w[2] < bound && w[3] < bound) {
            const uint32_t base = w[3];
            if (id[base] & 8) id[w[2]] |= 8, marks++;  // (further into one already marked)
            else if ((id[base] == 3 || id[base] == 4) && n >= 5 && w[4] < bound && id[w[4]] != 1) {
                id[w[2]] |= 8, marks++;
                if (id[base] == 4) ssbo = true;
            }
        } else if ((op == OP_LOAD || op == OP_COPY_OBJECT) && n >= 4 && w[2] < bound && w[3] < bound && (id[w[3]] & 8))
            id[w[2]] |= 8, marks++;
        i += n;
    }
    free(ptr_class), free(ptr_to), free(is_array);
    if (bad || !marks || !last_cap || !last_annot || last_annot < last_cap) { free(id); return NULL; }
    const bool need_ext = code[1] < 0x00010500u && !has_ext;
    const uint32_t caps[3] = {CAP_SHADER_NON_UNIFORM, CAP_UBO_ARRAY_NON_UNIFORM, CAP_SSBO_ARRAY_NON_UNIFORM};
    size_t add = marks * 3 + 3 * 2 + (need_ext ? 1 + 7 : 0);
    uint32_t *out = malloc((words + add) * sizeof *out);
    if (!out) { free(id); return NULL; }
    size_t o = 0;
    memcpy(out, code, last_cap * sizeof *out), o = last_cap;
    for (int k = 0; k < 3; k++)
        if (!has_caps[k] && (k != 2 || ssbo)) out[o++] = 2u << 16 | OP_CAPABILITY, out[o++] = caps[k];
    if (need_ext) {
        static const char name[28] = "SPV_EXT_descriptor_indexing";  // (27 letters and the 0: 7 words)
        out[o++] = 8u << 16 | OP_EXTENSION;
        memcpy(&out[o], name, 28), o += 7;
    }
    memcpy(&out[o], &code[last_cap], (last_annot - last_cap) * sizeof *out), o += last_annot - last_cap;
    for (uint32_t k = 0; k < bound; k++)
        if (id[k] & 8) out[o++] = 3u << 16 | OP_DECORATE, out[o++] = k, out[o++] = DEC_NON_UNIFORM;
    memcpy(&out[o], &code[last_annot], (words - last_annot) * sizeof *out), o += words - last_annot;
    free(id);
    *out_words = o;
    return out;
}
