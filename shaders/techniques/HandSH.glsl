// Orthonormal real spherical harmonics through l = 2, in world space.
float handSHBasis(int i, vec3 d) {
    switch (i) {
        case 0: return 0.28209479;
        case 1: return 0.48860251 * d.y;
        case 2: return 0.48860251 * d.z;
        case 3: return 0.48860251 * d.x;
        case 4: return 1.09254843 * d.x * d.y;
        case 5: return 1.09254843 * d.y * d.z;
        case 6: return 0.31539157 * (3.0 * d.z * d.z - 1.0);
        case 7: return 1.09254843 * d.x * d.z;
        default: return 0.54627422 * (d.x * d.x - d.y * d.y);
    }
}

vec3 handIncident(vec3 d, float band1, float band2) {
    vec3 light = handIncidentSH[0].rgb * handSHBasis(0, d);
    for (int i = 1; i < 9; ++i) {
        light += handIncidentSH[i].rgb * handSHBasis(i, d) * (i < 4 ? band1 : band2);
    }
    return max(light, vec3(0.0));
}
